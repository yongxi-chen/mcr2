"""Quick learning-rate pilot for MCR^2 on MNIST (same components as train_sup.py).

Trains for `--steps` mini-batches and prints the coding rates every `--log_every`
steps, so that we can pick a learning rate that makes the expansion/compression
dynamics visible within the (very limited) CPU budget of this reproduction.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch.utils.data import DataLoader

import train_func as tf
from loss import MaximalCodingRateReduction
import utils

ap = argparse.ArgumentParser()
ap.add_argument('--lr', type=float, default=0.05)
ap.add_argument('--steps', type=int, default=80)
ap.add_argument('--bs', type=int, default=500)
ap.add_argument('--train_size', type=int, default=12000)
ap.add_argument('--lcr', type=float, default=0.0)
ap.add_argument('--loss', default='mcr2', choices=['mcr2', 'ce'])
ap.add_argument('--log_every', type=int, default=10)
ap.add_argument('--num_threads', type=int, default=2)
ap.add_argument('--head_scale', type=float, default=10.0)
ap.add_argument('--clip', type=float, default=0.0)
ap.add_argument('--fd', type=int, default=128)
ap.add_argument('--eps', type=float, default=0.5)
ap.add_argument('--gam1', type=float, default=1.0)
args = ap.parse_args()

torch.set_num_threads(args.num_threads)
device = utils.get_device('cpu')
torch.manual_seed(0)

net = tf.load_architectures('resnet10mnist', args.fd, device=device)
net = net.to(memory_format=torch.channels_last)
trainset = tf.load_trainset('mnist', tf.load_transforms('default'), path='./data/')
trainset = tf.corrupt_labels('default')(trainset, args.lcr, 10)
trainset = tf.subset_dataset(trainset, args.train_size, 0)
loader = DataLoader(trainset, batch_size=args.bs, shuffle=True, drop_last=True,
                    num_workers=2)
criterion = MaximalCodingRateReduction(gam1=args.gam1, gam2=1., eps=args.eps,
                                      device=device)
head = None
if args.loss == 'ce':
    head = torch.nn.Linear(args.fd, trainset.num_classes).to(device)
    params = list(net.parameters()) + list(head.parameters())
    criterion = torch.nn.CrossEntropyLoss()
else:
    params = net.parameters()
opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)

t0 = time.time()
step = 0
while step < args.steps:
    for imgs, lbls in loader:
        imgs = imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        feats = net(imgs)
        if args.loss == 'mcr2':
            loss, le, lt = criterion(feats, lbls.to(device), num_classes=trainset.num_classes)
        else:
            loss = criterion(args.head_scale * head(feats), lbls.to(device))
            le = [loss.item(), 0.]
        opt.zero_grad(); loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(),
                                                     args.clip if args.clip > 0 else 1e9))
        opt.step()
        step += 1
        if step % args.log_every == 0 or step == 1:
            msg = ('step {:4d} loss {:8.4f} R {:7.3f} Rc {:7.3f} dR {:7.3f} '
                   'gnorm {:8.3f} ({:.1f} s/step)').format(step, loss.item(), le[0], le[1],
                                             le[0] - le[1], gnorm, (time.time() - t0) / step)
            print(msg, flush=True)
        if step >= args.steps:
            break
print('done', step, 'steps in %.1f s' % (time.time() - t0))
