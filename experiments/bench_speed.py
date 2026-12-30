"""Speed probe: how long does one training step take on this CPU-only box?

Used to decide the (documented) scale-down of the paper experiments.
"""
import time
import torch
import torch.nn as nn

torch.set_num_threads(2)
print("threads:", torch.get_num_threads(), "| cuda:", torch.cuda.is_available())

from architectures.resnet_mnist import ResNet10MNIST
from architectures.resnet_cifar import ResNet18


def bench(name, net, batch, iters=2):
    net = nn.DataParallel(net)
    opt = torch.optim.SGD(net.parameters(), lr=1e-3, momentum=0.9, weight_decay=5e-4)
    x = torch.randn(batch)
    t = time.time()
    for _ in range(iters):
        out = net(x)
        loss = out.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    dt = (time.time() - t) / iters
    per_img = dt / x.shape[0]
    print("%s %s: %8.1f ms/step (%.2f ms/img) -> %.2f h per 50k-image epoch"
          % (name, tuple(x.shape), dt * 1000, per_img * 1000, per_img * 50000 / 3600))


bench("ResNet10MNIST(fd=128)", ResNet10MNIST(128), (1000, 1, 32, 32))
bench("ResNet18(fd=128) CIFAR", ResNet18(128), (256, 3, 32, 32))
