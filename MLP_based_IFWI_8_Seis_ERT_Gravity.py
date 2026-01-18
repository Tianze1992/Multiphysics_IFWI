#from __future__ import print_function
"""
Implicit Full Waveform Inversion ( for isotropic-elastic ) with an implicit repreesentation neural network.
This module allows three types of network:
    - FWI:          A version full waveform inversion using RNN cell,
                    where each cell acts as a finite-difference operator, 
                    which takes the velocity (could be variable) as input and output shot gather.
    - IRN:          An implicit MLP neural network for image/velocity representation,
                    which takes coordinates as inputs, and output a (normalized) elastic model.
    - IFWI:         coords -> [NN] -> {vel} -> [RNN] -> shot_pred.

    
Main reference paper
(1) "Implicit Seismic Full Waveform Inversion With Deep Neural Representation", 
Jian Sun, Kristopher Innanen, Tianze Zhang, and Daniel Trad, 
Journal of Geophysical Research: Solid Earth, e2022JB025964

(2) "Multilayer Perceptron and Bayesian Neural Network-Based Elastic Implicit Full Waveform Inversion, 
T. Zhang, J. Sun, D. Trad and K. Innanen, 
IEEE Transactions on Geoscience and Remote Sensing, vol. 61, pp. 1-16, 2023    
"""
import os
import torch
import torch.utils.data
import numpy as np
import torch.nn as nn
from Gravity_field_modeling_test2 import Gravity_Kernel_Expanded
from rnn_fd_elastic2_well import rnn2D
from generator import gen_Segment2d
## Obtaining the ERT obs data
from Get_A_5_stable import get_A_5
from Get_S_5_stable import get_S_5_Schlumberger_V_plus_walk_away
from Get_D_5_stable_V2 import get_D_5_Schlumberger
from Get_potential_field_stable import get_potential_field_5_stable
import matplotlib.pyplot as plt


def repackage_hidden(h):
    """Wraps hidden states in new Variables, to detach them from their history."""
    if isinstance(h, torch.Tensor):
        return h.detach()
    else:
        return [repackage_hidden(v) for v in h]

#############################################################################################
# ##                            Implicit Neural Network Model                             ###
#############################################################################################
def repackage_hidden(h):
    """Wraps hidden states in new Variables, to detach them from their history."""
    if isinstance(h, torch.Tensor):
        return h.detach()
    else:
        return [repackage_hidden(v) for v in h]

#############################################################################################
# ##                            Implicit Neural Network Model                             ###
#############################################################################################
class IRN(torch.nn.Module):
    '''
    An Implicit Representation Network.
    
    neuron:             a list to define number of layers (length of the list) and number of neurons in each layer;
    activation:         'relu', 'tanh' or 'sine',
                        if 'sine' is chosen, then special initilizations are implemented (see SIREN paper).
    outermost_linear:   if True, then not activation function is applied on the last layer.
    '''
    def __init__(self, 
                 neuron=[2, 256, 256, 256, 256, 3], 
                 omega_0=30, 
                 activation='sine', 
                 bias=True, 
                 outermost_linear=False):
        super(IRN, self).__init__()
        self.omega_0 = omega_0
        self.neuron = neuron
        self.outermost_linear = outermost_linear
        
        self.linear = torch.nn.ModuleList()
        for idx in range(len(neuron)-1):
            self.linear.append(torch.nn.Linear(neuron[idx], neuron[idx+1], bias=bias))
        self.out1 = torch.nn.Linear(neuron[-1], 1)
        self.out2 = torch.nn.Linear(neuron[-1], 1)
        self.out3 = torch.nn.Linear(neuron[-1], 1)
        self.out4 = torch.nn.Linear(neuron[-1], 1)

        if activation == 'relu':
            self.omega_0 = 1
            self.activation = torch.nn.ReLU()
        elif activation == 'tanh':
            self.omega_0 = 1
            self.activation = torch.nn.Tanh()
        else:
            self.activation = torch.sin
            self.init_weights()
        
    def init_weights(self):
        with torch.no_grad():
            self.linear[0].weight.uniform_(-1 / self.neuron[0], 1 / self.neuron[0])
            for ix in range(1, len(self.linear)):
                self.linear[ix].weight.uniform_(-np.sqrt(12 / self.neuron[ix]) / self.omega_0, 
                                                 np.sqrt(12 / self.neuron[ix]) / self.omega_0)
            
    def forward(self, coords):
        coords = coords.clone().detach().requires_grad_(True)  # allows to take derivative w.r.t. input
        feature = self.activation(self.omega_0 * self.linear[0](coords))
        for ilayer, layer in enumerate(self.linear[1:]):
            feature = layer(feature)
            if not self.outermost_linear or ilayer + 2 < len(self.linear):
                feature = self.activation(self.omega_0 * feature)
            else:
                feature1 = self.out1(feature)
                feature2 = self.out2(feature)
                feature3 = self.out3(feature)
                feature4 = self.out4(feature)

        return feature1, feature2, feature3, feature4, coords


#############################################################################################
# ##                       Implicit Full Waveform Inversion  Model                        ###
#############################################################################################
class IFWI2D():
    def __init__(self, 
                 segment_size,
                 mean1, 
                 std1,
                 mean2, 
                 std2,
                 mean3, 
                 std3,
                 mean4, 
                 std4,
                 std_scale,
                 neuron, 
                 omega_0, 
                 activation, 
                 bias, 
                 outermost_linear,
                 ns, 
                 nz,
                 nx,
                 zs,
                 xs,
                 zr1, 
                 xr1,
                 zr2, 
                 xr2,
                 dz,
                 dt,
                 nt,
                 npad, 
                 order, 
                 vmax,
                 vpadding,
                 freeSurface,
                 source_pos_points_z_v, 
                 source_pos_points_x_v, 
                 source_pos_points_z_h, 
                 source_pos_points_x_h,  
                 I_current, 
                 Potential_padded, 
                 Potential_z_v, 
                 Potential_x_v, 
                 Potential_z_h, 
                 Potential_x_h,
                 dx_DC,
                 gravity_model_subduction,
                 g_data_points,
                 model_describe,
                 dtype,
                 device):
        """
        Args:
            segment_size            (int)        ---- the total discrete  number of t
            mean1,                  (float32)    ---- vp mean obtained from well log                         
            std1,                   (float32)    ---- vp std obtained from well log     
            mean2,                  (float32)    ---- vs mean obtained from well log
            std2,                   (float32)    ---- vs std obtained from well log
            mean3,                  (float32)    ---- rho mean obtained from well log
            std3,                   (float32)    ---- rho std obtained from well log
            mean4,                  (float32)    ---- resistivity mean obtained from well log
            std4,                   (float32)    ---- resistivity std obtained from well log
            std_scale,              (float32)    ---- scaling the std in case of the well log does not well represent the target area
            neuron,                 (list of int)---- defining the number of neurons of each NN later
            omega_0,                (float32)    ---- influencing the initialization of the weights        
            activation,             (string)     ---- defining the activation functions of the neural network
            bias,                   (Boolean)    ---- if bias is included in the neural network
            outermost_linear,       (Boolean)    ---- if True, then not activation function is applied on the last layer.
            ns,                     (float32)    ---- total number of the shots
            nz,                     (float32)    ---- total number of the grid points in z direction 
            nx,                     (float32)    ---- total number of the grid points in x direction 
            zs,                     (float32)    ---- shots positions in the z direction on the computational grid
            xs,                     (float32)    ---- shots positions in the x direction on the computational grid
            zr,                     (float32)    ---- receiver positions in the z direction on the computational grid
            xr,                     (float32)    ---- receiver positions in the x direction on the computational grid
            dz,                     (float32)    ---- receiver positions in the z direction on the computational grid
            dt,                     (float32)    ---- receiver positions in the x direction on the computational grid
            nt,                     (float32)    ---- the total discrete  number of t
            npad,                   (int)        ---- number of the PML absorbing layers
            order,                  (int)        ---- order of spatial finite difference
            vmax,                   (float32)    ---- the maximum value of the vs velocity for stable condiction calculation 
            vpadding,               (Boolean)    ---- if the elastic model needs to be padded
            freeSurface,            (Boolean)    ---- if we need the freeSurface modeling condition
            dtype,                  (dtype)      ---- the default datatype
            device,                 (device)     ---- CPU or GPU
        """
        super(IFWI2D, self).__init__()

        self.std1  = std1
        self.mean1 = mean1
        self.std2  = std2
        self.mean2 = mean2
        self.std3  = std3
        self.mean3 = mean3
        self.std_rho_e = std4
        self.mean_rho_e = mean4
        self.std_scale = std_scale
        self.nz = nz
        self.nx = nx
        self.neuron= neuron
        self.omega_0=omega_0
        self.activation=activation
        self.bias=bias
        self.outermost_linear=outermost_linear
        self.ns=ns
        self.zs=zs
        self.xs=xs
        self.zr1=zr1
        self.xr1=xr1
        self.zr2=zr2 
        self.xr2=xr2
        self.dz=dz
        self.dx=dz
        self.dt=dt
        self.nt = nt
        self.npad = npad
        self.order = order
        self.vmax=vmax
        self.vpadding=vpadding
        self.freeSurface=freeSurface
        self.dtype=dtype
        self.device = device
        self.segment_size = segment_size
        self.source_pos_points_z_v = source_pos_points_z_v
        self.source_pos_points_x_v = source_pos_points_x_v
        self.source_pos_points_z_h = source_pos_points_z_h
        self.source_pos_points_x_h = source_pos_points_x_h
        self.I_current = I_current
        self.Potential_padded = Potential_padded
        self.Potential_z_v = Potential_z_v
        self.Potential_x_v = Potential_x_v
        self.Potential_z_h = Potential_z_h
        self.Potential_x_h = Potential_x_h
        self.dx_DC = dx_DC
        self.gravity_model_subduction = gravity_model_subduction
        self.g_data_points = g_data_points
        self.model_describe = model_describe

        # setting up the coordinarte 
        self.nx_pad = self.nx + 2 * self.npad
        self.nz_pad = self.nz + self.npad if self.freeSurface else self.nz + 2 * self.npad
        self.Costfunction = torch.nn.MSELoss(reduction='sum')
        print("this is the the npad", self.npad)
        self.x = np.arange(0, self.nx) * self.dz  / 1000
        self.z = np.arange(0, self.nz) * self.dz  / 1000
        self.X, self.Z = np.meshgrid(self.x[None,:], self.z[:,None])
        self.X = torch.from_numpy(self.X).type(dtype = self.dtype).to(self.device)
        self.Z = torch.from_numpy(self.Z).type(dtype = self.dtype).to(self.device)
        self.coords = torch.stack([self.X, self.Z], dim=-1).to(self.device)[None, :]  # shape [1, nz, nx, 4]
        self.t = self.dt * torch.arange(0, self.nt, dtype=self.dtype)                 # create time vector
        
        self.rnn = rnn2D( self.nz, self.nx, self.zs, self.xs, self.zr1, self.xr1, self.zr2, self.xr2, self.dz, self.dt, self.npad, self.order, self.vmax, self.freeSurface, self.dtype, self.device).to(self.device)
        # defining the forward modeling engine
        self.vel_net = IRN(neuron=self.neuron, omega_0=self.omega_0, activation=self.activation, outermost_linear=self.outermost_linear).to(self.device)
        
    def train(self, 
              MaxIter, 
              wavelet, 
              shots, 
              dg_true,
              Dv_obs,
              Dh_obs,
              option=0, 
              log_interval=1, 
              gravity_data_loss_lambda = 1e-4,
              DC_data_loss_lambda = 1e-4,
              model_loss_lambda = 1e-4,
              model_corss_vp_sigma_lambda = 1e-4,
              resume_file_name=None):

        params = self.vel_net.parameters() 
        # defining the network weights as the parameters
        optimizer0 = torch.optim.Adam(lr=(5e-5),params = params)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer0, step_size=100, gamma=0.8)
          
        resume_from_epoch = 0
        train_loss_history = []
        
        
        
        #defining the list which record the training history 
        vmodel1_list = [] 
        vmodel2_list = []
        vmodel3_list = []
        NN_estimated_density_anomaly_model_list  = []
        sigma_model_list= []
        dg_syn_list = []
        for epoch in range(resume_from_epoch, MaxIter):
            loss, vmodel1, vmodel2, vmodel3, dg_syn, NN_estimated_density_anomaly_model, sigma_model = self.train_one_epoch(gravity_data_loss_lambda, DC_data_loss_lambda,model_loss_lambda, model_corss_vp_sigma_lambda, optimizer0, scheduler,wavelet, shots, dg_true, Dv_obs, Dh_obs, option,)
            
            if epoch % log_interval == 0 or epoch == MaxIter - 1:
                print("Epoch: {:5d}, Loss: {:.4e}".format(epoch, loss.item()))
            vmodel1_list.append(vmodel1.squeeze().cpu().detach().numpy())
            vmodel2_list.append(vmodel2.squeeze().cpu().detach().numpy())
            vmodel3_list.append(vmodel3.squeeze().cpu().detach().numpy())
            dg_syn_list.append(dg_syn.cpu().detach().numpy())
            train_loss_history.append(loss.cpu().detach().numpy())
            NN_estimated_density_anomaly_model_list.append(NN_estimated_density_anomaly_model)
            sigma_model_list.append(sigma_model.cpu().detach().numpy())


            torch.save(train_loss_history,'./Inversion_arc_results_weathering_layer/train_loss_history_Salt_model_'+str(self.model_describe)+'_g_lamda'+str(gravity_data_loss_lambda)+'.pt')
            torch.save(vmodel1_list,'./Inversion_arc_results_weathering_layer/vmodel1_list_Salt_model_'+str(self.model_describe)+'_g_lamda'+str(gravity_data_loss_lambda)+'.pt')
            torch.save(vmodel2_list,'./Inversion_arc_results_weathering_layer/vmodel2_list_Salt_model_'+str(self.model_describe)+'_g_lamda'+str(gravity_data_loss_lambda)+'.pt')
            torch.save(vmodel3_list,'./Inversion_arc_results_weathering_layer/vmodel3_list_Salt_model_'+str(self.model_describe)+'_g_lamda'+str(gravity_data_loss_lambda)+'.pt')
            torch.save(dg_syn_list, './Inversion_arc_results_weathering_layer/dg_syn_list_Salt_model_'+str(self.model_describe)+'_g_lamda'+str(gravity_data_loss_lambda)+'.pt')
            torch.save(NN_estimated_density_anomaly_model_list,
                       './Inversion_arc_results_weathering_layer/NN_estimated_density_anomaly_model_list_Salt_model_'+str(self.model_describe)+'_g_lamda'+str(gravity_data_loss_lambda)+'.pt')
            torch.save(sigma_model_list, './Inversion_arc_results_weathering_layer/sigma_model_list_Salt_model_'+str(self.model_describe)+'_g_lamda'+str(gravity_data_loss_lambda)+'.pt')
        return train_loss_history, dg_syn_list,  sigma_model_list, 

    def train_one_epoch(self, gravity_data_loss_lambda, DC_data_loss_lambda, model_loss_lambda, model_corss_vp_sigma_lambda, optimizer0, scheduler, wavelet=None, shots=None, dg_true=None, Dv_obs=None, Dh_obs=None, option=0):
        '''
        (1) Obtaining the elastic parameters, and the synthetic data
        (2) Calculate objective function 
        (3) backward propagating the residual and update the weights in NN
        '''
        shots = shots.to(self.device)
        loss = 0
        for iseg, (segWavelet, segData) in enumerate(gen_Segment2d(wavelet, shots, segment_size=self.segment_size, option=option)):
            optimizer0.zero_grad()
            # step (1)
            vx_save, vz_save, txx_save, tzz_save, txz_save, segment_ytPred_x,segment_ytPred_z, segment_ytPred_x_bt,segment_ytPred_z_bt,vmodel1, vmodel2, vmodel3, dg_syn, NN_estimated_density_anomaly_model, Dv_syn, Dh_syn, sigma_model  = self.forward_process_seismic_gravity(segWavelet, option) 

            vx_save = repackage_hidden(vx_save)
            vz_save = repackage_hidden(vz_save)
            txx_save = repackage_hidden(txx_save)
            tzz_save = repackage_hidden(tzz_save)
            txz_save = repackage_hidden(txz_save)
            
            # step (2)
            shots_pred= torch.cat((segment_ytPred_x.reshape(1, len(self.xs),len(self.t), len(self.xr1)),
                                   segment_ytPred_z.reshape(1, len(self.xs),len(self.t), len(self.xr1)),
                                   segment_ytPred_x_bt.reshape(1, len(self.xs),len(self.t), len(self.xr2)),
                                   segment_ytPred_z_bt.reshape(1, len(self.xs),len(self.t), len(self.xr2))),dim=0)

            loss_Seg = self.Costfunction(shots_pred, segData)
            loss_gravity =(self.Costfunction(dg_syn, dg_true)*gravity_data_loss_lambda)
            print("DCv obs data shape",Dv_obs.shape, Dv_obs.mean())
            print("DCh obs data shape",Dh_obs.shape, Dh_obs.mean())
            loss_DC  = (self.Costfunction(Dv_syn, Dv_obs) + self.Costfunction(Dh_syn, Dh_obs))*DC_data_loss_lambda

            loss_model  = (self.model_loss_term(vmodel1, (1.0/sigma_model), vmodel3))*model_loss_lambda

            corss_gradient_1 = self.model_cross_gradient_term(vmodel1, (1.0/sigma_model), self.dx, self.dz)*model_corss_vp_sigma_lambda

            print("seismic loss: {:4e}, gravity loss: {:.4e}, DC loss: {:.4e}, model loss: {:.4e}, Cross Gradient loss: {:0.6}".format(loss_Seg.item(), loss_gravity.item(), loss_DC.item(),loss_model.item(), corss_gradient_1.item()))
            total_loss = loss_Seg + loss_gravity + loss_DC + corss_gradient_1

            # step (3)
            total_loss.backward()
            optimizer0.step()
            scheduler.step()
            total_loss += total_loss.detach()

        return total_loss.cpu().detach(), vmodel1, vmodel2, vmodel3, dg_syn, NN_estimated_density_anomaly_model, sigma_model

    def model_loss_term(self, vp_model, resistivity_model, dencisty_model):
        vp_informed_rho = 6.8139e-6*vp_model**2 + (-0.030801)*vp_model +  (-0.014537)*dencisty_model.mean() + 75.2204 + 12
        print("this is the value of Vp informed rho", vp_informed_rho)
        model_loss_term = self.Costfunction(vp_informed_rho.squeeze(), resistivity_model.squeeze())


        return model_loss_term
    def model_cross_gradient_term(self, field1, field2, dx, dz):
        field1 =  field1.squeeze()
        field2 =  field2.squeeze()
        grad_x1 = torch.zeros_like(field1)
        grad_z1 = torch.zeros_like(field1)
        
        # 内部点使用中心差分
        grad_x1[1:-1, :] = (field1[2:, :] - field1[:-2, :]) / (2 * dx)
        grad_z1[:, 1:-1] = (field1[:, 2:] - field1[:, :-2]) / (2 * dz)
        
        # 边界处理（单向差分）
        grad_x1[0,  :] = (field1[1, :]  - field1[0,  :]) / dx    # 左边界
        grad_x1[-1, :] = (field1[-1, :] - field1[-2, :]) / dx    # 右边界
        grad_z1[:,  0] = (field1[:, 1]  - field1[:,  0]) / dz    # 上边界
        grad_z1[:, -1] = (field1[:, -1] - field1[:, -2]) / dz    # 下边界
        ############################################################################
        ############################################################################
        ############################################################################
        ############################################################################

        grad_x2 = torch.zeros_like(field2)
        grad_z2 = torch.zeros_like(field2)
        
        # 内部点使用中心差分
        grad_x2[1:-1, :] = (field2[2:, :] - field2[:-2, :]) / (2 * dx)
        grad_z2[:, 1:-1] = (field2[:, 2:] - field2[:, :-2]) / (2 * dz)
        
        # 边界处理（单向差分）
        grad_x2[0,  :] = (field2[1, :]  - field2[0,  :]) / dx       # 左边界
        grad_x2[-1, :] = (field2[-1, :] - field2[-2, :]) / dx    # 右边界
        grad_z2[:,  0] = (field2[:, 1]  - field2[:,  0]) / dz       # 上边界
        grad_z2[:, -1] = (field2[:, -1] - field2[:, -2]) / dz    # 下边界

        # 计算交叉梯度项（标量叉积）
        cross_grad = grad_x1 * grad_z2 - grad_z1 * grad_x2
        
        
        return cross_grad.sum()
            
    def forward_process_seismic_gravity(self, wavelet=None,option=0):
        '''
        (1) using the NN to generate elastic models, vmodel1, vmodel2, and vmodel3, using the coordinate information as input
        (2) scaling the output of the NN properly, with mean, and std obtained from the well log 
        (3) feed the RNN the elastic parameters and generate the synthetic data
        '''
        # step (1) using neural network to generate features
        vmodel1, vmodel2, vmodel3, rho_e_feature, _ = self.vel_net(self.coords)
        
        # gravity data modeling
        nz_gravity, nx_gravity = vmodel3.squeeze()[::self.gravity_model_subduction, ::self.gravity_model_subduction].shape
        dz_gravity, dx_gravity = self.gravity_model_subduction*self.dz, self.gravity_model_subduction*self.dx
        self.Gravity_Kernel_Expanded_func = Gravity_Kernel_Expanded(self.g_data_points, nz_gravity, nx_gravity, dz_gravity, dx_gravity, self.device)
        dg_syn =self.Gravity_Kernel_Expanded_func(((vmodel3* (self.std3*self.std_scale) +self.mean3).squeeze())
                                                   [::self.gravity_model_subduction, ::self.gravity_model_subduction]*1000 - self.mean3*1000)/1000
        NN_estimated_density_anomaly_model = (((vmodel3* (self.std3*self.std_scale)).squeeze())[::self.gravity_model_subduction, ::self.gravity_model_subduction].cpu().detach()).numpy()

        #fig = plt.figure(figsize=(18, 6))
        #gs = fig.add_gridspec(2, 1)
        #ax = fig.add_subplot(gs[0, 0])
        #ax.plot(self.Gravity_Kernel_Expanded_func.dis_s,dg_syn.cpu().detach().numpy(), 'r--',linewidth=2) #row=0, col=0
        #ax.set(xlabel='X Profile (m)', ylabel='Gravity (mGal)')

        
        # seismic data modeling
        vmodel1 = vmodel1* (self.std1*self.std_scale) + self.mean1
        vmodel1 = torch.reshape(vmodel1,(1,self.nz,self.nx))*1000
        vmodel2 = vmodel2* (self.std2*self.std_scale) + self.mean2
        vmodel2 = torch.reshape(vmodel2,(1,self.nz,self.nx))*1000
        vmodel3 = vmodel3* (self.std3*self.std_scale) + self.mean3
        vmodel3 = torch.reshape(vmodel3,(1,self.nz,self.nx))*1000
        vx_save, vz_save, txx_save, tzz_save, txz_save, \
        segment_ytPred_x,segment_ytPred_z,segment_ytPred_x_bt,segment_ytPred_z_bt,\
        _, _, _, _ = self.rnn(vmodel1, vmodel2, vmodel3, wavelet, option)

        # resistivity data modeling
        rho_e_feature = rho_e_feature* (self.std_rho_e) + self.mean_rho_e
        sigma_model = 1.0/torch.reshape(rho_e_feature,(1,self.nz,self.nx)).squeeze()
        print("these are the values of rho_e_model", sigma_model)

        A = get_A_5(sigma_model, self.dx_DC)
        S_v = get_S_5_Schlumberger_V_plus_walk_away(sigma_model, self.source_pos_points_z_v, self.source_pos_points_x_v, self.source_pos_points_z_h, self.source_pos_points_x_h,  self.I_current, self.dx_DC)

        Potential_v, Potential_padded = get_potential_field_5_stable(sigma_model, A, S_v, self.device)
        Dv_syn, Dh_syn  = get_D_5_Schlumberger(sigma_model, Potential_padded, self.Potential_z_v, self.Potential_x_v, self.Potential_z_h, self.Potential_x_h, self.I_current, self.dx_DC, self.device)
        print("DCv syn data shape",Dv_syn.shape, Dv_syn.mean())
        print("DCh syn data shape",Dh_syn.shape, Dh_syn.mean())
        
        
        return vx_save, vz_save, txx_save, tzz_save, txz_save, segment_ytPred_x,segment_ytPred_z, segment_ytPred_x_bt,segment_ytPred_z_bt,vmodel1, vmodel2, vmodel3, dg_syn, NN_estimated_density_anomaly_model, Dv_syn, Dh_syn, sigma_model
    
    def predict(self):

        vmodel1, vmodel2, vmodel3, _ = self.vel_net(self.coords)
        vmodel1 = vmodel1* self.std1*self.std_scale + self.mean1
        vmodel1 = torch.reshape(vmodel1,(1,self.nz,self.nx))*1000
        vmodel2 = vmodel2 * self.std2*self.std_scale + self.mean2
        vmodel2 = torch.reshape(vmodel2,(1,self.nz,self.nx))*1000
        vmodel3 = vmodel3 * self.std3*self.std_scale + self.mean3
        vmodel3 = torch.reshape(vmodel3,(1,self.nz,self.nx))*1000
        
        return vmodel1, vmodel2, vmodel3
