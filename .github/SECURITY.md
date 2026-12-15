# Security Policy

## Supported versions

Security fixes go to the latest code on `main`.

## Reporting a vulnerability

Please report security issues privately to **security@roboflow.com**. Do not open a public issue for a vulnerability.

Include, if you can:

- a description of the problem and its impact
- steps to reproduce or a proof of concept
- the commit, Python version and operating system you used

## Model weights

PyTorch checkpoint files such as `.pt` and `.pth` are commonly pickle-based, so loading one can run arbitrary code. Only load weights from sources you trust.
