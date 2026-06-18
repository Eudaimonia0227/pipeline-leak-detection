import torch
from torch.autograd import Function


class Covpool(Function):
    @staticmethod
    def forward(ctx, input_tensor):
        x = input_tensor
        batch_size = x.data.shape[0]
        dim = x.data.shape[1]
        h = x.data.shape[2]
        w = x.data.shape[3]
        m = h * w

        x = x.reshape(batch_size, dim, m)
        i_hat = (-1.0 / m / m) * torch.ones(m, m, device=x.device) + (1.0 / m) * torch.eye(m, m, device=x.device)
        i_hat = i_hat.view(1, m, m).repeat(batch_size, 1, 1).type(x.dtype)
        y = x.bmm(i_hat).bmm(x.transpose(1, 2))
        ctx.save_for_backward(input_tensor, i_hat)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        input_tensor, i_hat = ctx.saved_tensors
        x = input_tensor

        batch_size = x.data.shape[0]
        dim = x.data.shape[1]
        h = x.data.shape[2]
        w = x.data.shape[3]
        m = h * w

        x = x.reshape(batch_size, dim, m)
        grad_input = grad_output + grad_output.transpose(1, 2)
        grad_input = grad_input.bmm(x).bmm(i_hat)
        grad_input = grad_input.reshape(batch_size, dim, h, w)
        return grad_input


def CovpoolLayer(var):
    return Covpool.apply(var)
