import torch
from torch import nn

def conv_block(a,b,dim):
    Conv=nn.Conv2d if dim==2 else nn.Conv3d
    Norm=nn.BatchNorm2d if dim==2 else nn.BatchNorm3d
    return nn.Sequential(Conv(a,b,3,padding=1,bias=False),Norm(b),nn.ReLU(inplace=True),
                          Conv(b,b,3,padding=1,bias=False),Norm(b),nn.ReLU(inplace=True))
class UNet(nn.Module):
    def __init__(self,dim=2,base=24,out_ch=2):
        super().__init__()
        Conv=nn.Conv2d if dim==2 else nn.Conv3d
        Pool=nn.MaxPool2d if dim==2 else nn.MaxPool3d
        Up=nn.ConvTranspose2d if dim==2 else nn.ConvTranspose3d
        self.pool=Pool(2)
        self.e1=conv_block(1,base,dim); self.e2=conv_block(base,base*2,dim)
        self.e3=conv_block(base*2,base*4,dim); self.e4=conv_block(base*4,base*8,dim)
        self.u3=Up(base*8,base*4,2,2); self.d3=conv_block(base*8,base*4,dim)
        self.u2=Up(base*4,base*2,2,2); self.d2=conv_block(base*4,base*2,dim)
        self.u1=Up(base*2,base,2,2); self.d1=conv_block(base*2,base,dim)
        self.head=Conv(base,out_ch,1)
    def forward(self,x):
        # Pad spatial dimensions to a multiple of 8 for three pooling stages,
        # then crop logits back to the exact original field of view.
        original = x.shape[2:]
        pads = []
        for n in reversed(original):
            extra = (8 - (n % 8)) % 8
            pads.extend([0, extra])
        if any(pads):
            x = torch.nn.functional.pad(x, pads)
        a=self.e1(x); b=self.e2(self.pool(a)); c=self.e3(self.pool(b)); d=self.e4(self.pool(c))
        z=self.d3(torch.cat((self.u3(d),c),1))
        z=self.d2(torch.cat((self.u2(z),b),1))
        z=self.d1(torch.cat((self.u1(z),a),1))
        logits=self.head(z)
        slices = tuple(slice(0,n) for n in original)
        return logits[(slice(None),slice(None),*slices)]
