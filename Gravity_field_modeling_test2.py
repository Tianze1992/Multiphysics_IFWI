import numpy as np
import torch
import math
class Gravity_Kernel_Expanded(torch.nn.Module):
    def __init__(self, Ndatapoints, nz, nx, dz, dx, device):
        super(Gravity_Kernel_Expanded, self).__init__()

        Ndatapoints = Ndatapoints;  # number of data points
        xs = np.linspace(0, dx*nx, Ndatapoints)  # define x of data points
        ys = np.ones_like(xs)*1  # define y of data points
        dis_s = np.sqrt((xs-xs[0])**2 + (ys-ys[0])**2);  # compute distance from the first data point

        # model space
        Z0 = 0              # the shallower depth in model space  
        ZEND = nz*dz        # the deepest depth in model space 
        dZ = dz           # the width of prisms in z direction
        Pad_Length = 200   # padding length to minimize the edge effect

        CX = nx            # number of prisms in x axis
        CZ = nz           # number of prisms in z axis

        Azimuth = math.atan2(xs[-1]-xs[0],ys[-1]-ys[0])
        xmodel = np.linspace(xs[0]-Pad_Length*math.sin(Azimuth),xs[-1]+Pad_Length*math.sin(Azimuth),CX)
        ymodel = np.linspace(ys[0]-Pad_Length*math.cos(Azimuth) ,ys[-1]+Pad_Length*math.cos(Azimuth) ,CX)
        dismodel = np.linspace(dis_s[0]-Pad_Length,dis_s[-1]+Pad_Length,CX)
        zmodel = np.linspace(Z0,ZEND,CZ)

        X, Z = np.meshgrid(xmodel, zmodel)
        Y, Z = np.meshgrid(ymodel, zmodel)
        DISMODEL, Z = np.meshgrid(dismodel, zmodel)
            
            
        dx=abs(X[0,1]-X[0,0]) 
        print("this is the value of the dx", dx)
        dy=abs(Y[0,1]-Y[0,0])
        dz = abs(Z[1,0]-Z[0,0])
        dDis = abs(DISMODEL[0,1]-DISMODEL[0,0])
        dx=abs(X[0,1]-X[0,0]) # Prisms dimension along x
        dz=abs(Z[1,0]-Z[0,0]) # thickness of prisms
        self.device = device
        
        cGrav = 6.67408e-11
        
        CX = len(X[0])   # Prisms along x
        CZ = len(Z)      # Prisms along z
        CTOT=CX*CZ       # Total number of prisms

        A = np.ones((len(xs), CTOT))
        
        Ximat = np.matmul(np.diag(xs),A)
        Xjmat = np.matmul(A,np.diag(X.flatten('F')))
        Zjmat = np.matmul(A,np.diag(Z.flatten('F')))
        shiftx = (dx/2)*A
        shiftz = (dz/2)*A
        
        Xplus = Ximat-Xjmat+shiftx
        Xminus=Ximat-Xjmat-shiftx
        Zplus=Zjmat+shiftz
        Zminus=Zjmat-shiftz
        Xplus2= np.power(Xplus,2)
        Xminus2=np.power(Xminus,2)
        Zplus2= np.power(Zplus,2)
        Zminus2=  np.power(Zminus,2)
        
        # Distance and angles
        r1 = np.power(Zminus2+Xplus2,0.5)
        r2 = np.power(Zplus2+Xplus2,0.5)
        r3 = np.power(Zminus2+Xminus2,0.5)
        r4 = np.power(Zplus2+Xminus2,0.5)
        
        teta1 = np.arctan2(Xplus,Zminus)
        teta2 = np.arctan2(Xplus,Zplus)
        teta3 = np.arctan2(Xminus,Zminus)
        teta4 = np.arctan2(Xminus,Zplus)
        
        r2r3 = np.multiply(r2,r3)
        r1r4 = np.multiply(r1,r4)

        at = np.log(np.divide(r2r3,r1r4))
        term1 = np.multiply(Xplus,at)
        term2 = np.multiply(2*shiftx,np.log(np.divide(r4,r3)))
        term3 = np.multiply(Zplus,teta4-teta2)
        term4 = np.multiply(Zminus,teta3-teta1)
    
        self.A = (torch.as_tensor((2*cGrav*(term1+term2-term3+term4)), dtype=torch.float32).to(self.device))*1e8

        self.dis_s = dis_s
        self.Ndatapoints = Ndatapoints
        self.CX = CX
        self.CZ = CZ
        self.dZ = dZ
    def forward(self, model):

        dg_true = self.A @ model.squeeze().t().contiguous().view(-1) # Unit(mGal)   # true gravity data without noise  

        return dg_true