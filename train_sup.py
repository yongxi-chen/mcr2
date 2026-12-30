import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

import train_func as tf
from loss import MaximalCodingRateReduction
import utils



parser = argparse.ArgumentParser(description='Supervised Learning')
parser.add_argument('--arch', type=str, default='resnet18',
                    help='architecture for deep neural network (default: resnet18)')
parser.add_argument('--fd', type=int, default=128,
                    help='dimension of feature dimension (default: 128)')
parser.add_argument('--data', type=str, default='cifar10',
                    help='dataset for training (default: CIFAR10)')
parser.add_argument('--epo', type=int, default=800,
                    help='number of epochs for training (default: 800)')
parser.add_argument('--bs', type=int, default=1000,
                    help='input batch size for training (default: 1000)')
parser.add_argument('--lr', type=float, default=0.001,
                    help='learning rate (default: 0.001)')
parser.add_argument('--mom', type=float, default=0.9,
                    help='momentum (default: 0.9)')
parser.add_argument('--wd', type=float, default=5e-4,
                    help='weight decay (default: 5e-4)')
parser.add_argument('--gam1', type=float, default=1.,
                    help='gamma1 for tuning empirical loss (default: 1.)')
parser.add_argument('--gam2', type=float, default=1.,
                    help='gamma2 for tuning empirical loss (default: 1.)')
parser.add_argument('--eps', type=float, default=0.5,
                    help='eps squared (default: 0.5)')
parser.add_argument('--corrupt', type=str, default="default",
                    help='corruption mode. See corrupt.py for details. (default: default)')
parser.add_argument('--lcr', type=float, default=0.,
                    help='label corruption ratio (default: 0)')
parser.add_argument('--lcs', type=int, default=10,
                    help='label corruption seed for index randomization (default: 10)')
parser.add_argument('--tail', type=str, default='',
                    help='extra information to add to folder name')
parser.add_argument('--transform', type=str, default='default',
                    help='transform applied to trainset (default: default')
parser.add_argument('--save_dir', type=str, default='./saved_models/',
                    help='base directory for saving PyTorch model. (default: ./saved_models/)')
parser.add_argument('--data_dir', type=str, default='./data/',
                    help='base directory for saving PyTorch model. (default: ./data/)')
parser.add_argument('--pretrain_dir', type=str, default=None,
                    help='load pretrained checkpoint for assigning labels')
parser.add_argument('--pretrain_epo', type=int, default=None,
                    help='load pretrained epoch for assigning labels')
# --- additions (see README "Reproduction" section) -------------------------
parser.add_argument('--seed', type=int, default=10,
                    help='seed of the network initialization (default: 10)')
parser.add_argument('--loss', type=str, default='mcr2', choices=['mcr2', 'ce'],
                    help='objective used for training (default: mcr2). '
                         '"ce" trains the same backbone with a linear head and '
                         'cross-entropy, which is the baseline of the paper.')
parser.add_argument('--device', type=str, default=None,
                    help='device to train on, e.g. cuda:0 or cpu '
                         '(default: auto-detect, CUDA when available)')
parser.add_argument('--num_threads', type=int, default=None,
                    help='number of intra-op CPU threads (default: torch default)')
parser.add_argument('--train_size', type=int, default=0,
                    help='train on a deterministic subset of the trainset '
                         '(default: 0 = use all the samples)')
parser.add_argument('--subset_seed', type=int, default=0,
                    help='seed used for `--train_size` subsampling (default: 0)')
parser.add_argument('--channels_last', action='store_true',
                    help='use channels_last memory format (faster convs on CPU)')
parser.add_argument('--clip', type=float, default=0.0,
                    help='max norm of the gradient clipping (0 = disabled). MCR^2 can '
                         'collapse the feature expansion when a large step is taken; '
                         'clipping makes larger learning rates usable.')
parser.add_argument('--head_scale', type=float, default=1.0,
                    help='logit scale of the linear head used with `--loss ce`; the '
                         'features of this repository are L2-normalized, so the head '
                         'acts as a cosine classifier. (default: 1.0)')
args = parser.parse_args()


device = utils.get_device(args.device)
if args.num_threads is not None:
    torch.set_num_threads(args.num_threads)
# every run of a comparison shares this seed, so that only the objective and the
# label corruption differ between them
torch.manual_seed(args.seed)

## Pipelines Setup
loss_tag = '' if args.loss == 'mcr2' else '_loss{}'.format(args.loss)
model_dir = os.path.join(args.save_dir,
               'sup_{}+{}_{}_epo{}_bs{}_lr{}_mom{}_wd{}_gam1{}_gam2{}_eps{}_lcr{}{}{}'.format(
                    args.arch, args.fd, args.data, args.epo, args.bs, args.lr, args.mom,
                    args.wd, args.gam1, args.gam2, args.eps, args.lcr, loss_tag, args.tail))
utils.init_pipeline(model_dir)

## Prepare for Training
if args.pretrain_dir is not None:
    net, _ = tf.load_checkpoint(args.pretrain_dir, args.pretrain_epo, device=device)
    utils.update_params(model_dir, args.pretrain_dir)
else:
    net = tf.load_architectures(args.arch, args.fd, device=device)
if args.channels_last:
    net = net.to(memory_format=torch.channels_last)
transforms = tf.load_transforms(args.transform)
trainset = tf.load_trainset(args.data, transforms, path=args.data_dir)
trainset = tf.corrupt_labels(args.corrupt)(trainset, args.lcr, args.lcs)
trainset = tf.subset_dataset(trainset, args.train_size, args.subset_seed)
trainloader = DataLoader(trainset, batch_size=args.bs, drop_last=True, num_workers=2)

if args.loss == 'mcr2':
    criterion = MaximalCodingRateReduction(gam1=args.gam1, gam2=args.gam2, eps=args.eps,
                                           device=device)
    head = None
    optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=args.mom, weight_decay=args.wd)
else:  # cross-entropy baseline: linear head on top of the (normalized) features
    criterion = nn.CrossEntropyLoss()
    head = nn.Linear(args.fd, trainset.num_classes).to(device)
    optimizer = optim.SGD(list(net.parameters()) + list(head.parameters()),
                          lr=args.lr, momentum=args.mom, weight_decay=args.wd)
scheduler = lr_scheduler.MultiStepLR(optimizer, [200, 400, 600], gamma=0.1)
utils.save_params(model_dir, vars(args))

## Training
for epoch in range(args.epo):
    for step, (batch_imgs, batch_lbls) in enumerate(trainloader):
        batch_imgs = batch_imgs.to(device, non_blocking=True)
        batch_lbls = batch_lbls.to(device, non_blocking=True)
        if args.channels_last:
            batch_imgs = batch_imgs.to(memory_format=torch.channels_last)
        features = net(batch_imgs)
        if args.loss == 'mcr2':
            loss, loss_empi, loss_theo = criterion(features, batch_lbls,
                                                   num_classes=trainset.num_classes)
        else:
            # corrupt.py stores the labels as int32; cross-entropy needs int64
            loss = criterion(args.head_scale * head(features), batch_lbls.long())
            loss_empi = [loss.item(), 0.]
            loss_theo = [0., 0.]
        optimizer.zero_grad()
        loss.backward()
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]['params'], args.clip)
        optimizer.step()

        utils.save_state(model_dir, epoch, step, loss.item(), *loss_empi, *loss_theo)
    scheduler.step()
    utils.save_ckpt(model_dir, net, epoch)
    if head is not None:  # cross-entropy baseline: keep the linear head as well
        torch.save(head.state_dict(), os.path.join(
            model_dir, 'checkpoints', 'head-epoch{}.pt'.format(epoch)))
    print("epoch {} done. loss: {:.4f}".format(epoch, loss.item()), flush=True)
print("training complete.")
