import torch
import torch.nn.functional as F

def get_1d_index(Potential_z, Potential_x, nz):
    return Potential_x * nz + Potential_z

def get_D_5_Schlumberger(sigma, Potential_padded,  Potential_z_v, Potential_x_v, Potential_z_h, Potential_x_h, I_current, h, device):
    nz, nx = sigma.shape
    Dv1= torch.zeros(Potential_x_v.shape[0], Potential_padded.shape[0])
    Dv2= torch.zeros(Potential_x_v.shape[0], Potential_padded.shape[0])
    Dv3= torch.zeros(Potential_x_v.shape[0], Potential_padded.shape[0])
    Dv4= torch.zeros(Potential_x_v.shape[0], Potential_padded.shape[0])
    Dv5= torch.zeros(Potential_x_v.shape[0], Potential_padded.shape[0])
    Dv6= torch.zeros(Potential_x_v.shape[0], Potential_padded.shape[0])
    Dv7= torch.zeros(Potential_x_v.shape[0], Potential_padded.shape[0])
    Dv8= torch.zeros(Potential_x_v.shape[0], Potential_padded.shape[0])
    Dv9= torch.zeros(Potential_x_v.shape[0], Potential_padded.shape[0])
    Dv10= torch.zeros(Potential_x_v.shape[0], Potential_padded.shape[0])
    Dv11= torch.zeros(Potential_x_v.shape[0], Potential_padded.shape[0])
    Dv12= torch.zeros(Potential_x_v.shape[0], Potential_padded.shape[0])


    Dh1= torch.zeros(Potential_x_h.shape[0], Potential_padded.shape[0])
    Dh2= torch.zeros(Potential_x_h.shape[0], Potential_padded.shape[0])
    Dh3= torch.zeros(Potential_x_h.shape[0], Potential_padded.shape[0])
    Dh4= torch.zeros(Potential_x_h.shape[0], Potential_padded.shape[0])
    Dh5= torch.zeros(Potential_x_h.shape[0], Potential_padded.shape[0])
    Dh6= torch.zeros(Potential_x_h.shape[0], Potential_padded.shape[0])
    Dh7= torch.zeros(Potential_x_h.shape[0], Potential_padded.shape[0])
    

    apparent_rho = torch.zeros(Potential_padded.shape[0])
    for i_s in range(Potential_padded.shape[0]):
        #print(Potential_padded[i_s, Potential_z, Potential_x_1])
        #print(Potential_padded[i_s, Potential_z, Potential_x_2])
        Dv1[:, i_s] = Potential_padded[i_s, Potential_z_v, Potential_x_v]
        #Dv2[:, i_s] = Potential_padded[i_s, Potential_z_v, Potential_x_v+2]
        #Dv3[:, i_s] = Potential_padded[i_s, Potential_z_v, Potential_x_v-4]
        #Dv4[:, i_s] = Potential_padded[i_s, Potential_z_v, Potential_x_v+4]
        #Dv5[:, i_s] = Potential_padded[i_s, Potential_z_v, Potential_x_v-8]
        #Dv6[:, i_s] = Potential_padded[i_s, Potential_z_v, Potential_x_v+8]
        #Dv7[:, i_s] = Potential_padded[i_s, Potential_z_v, Potential_x_v-16]
        #Dv8[:, i_s] = Potential_padded[i_s, Potential_z_v, Potential_x_v+16]
        #Dv9[:, i_s] = Potential_padded[i_s, Potential_z_v, Potential_x_v-32]
        #Dv10[:, i_s] = Potential_padded[i_s, Potential_z_v, Potential_x_v+32]
        #Dv11[:, i_s] = Potential_padded[i_s, Potential_z_v, Potential_x_v-50]
        #Dv12[:, i_s] = Potential_padded[i_s, Potential_z_v, Potential_x_v+50]

        Dh1[:, i_s]  = Potential_padded[i_s, Potential_z_h, Potential_x_h]
        #Dh2[:, i_s]  = Potential_padded[i_s, Potential_z_h+2, Potential_x_h]
        #Dh3[:, i_s]  = Potential_padded[i_s, Potential_z_h+4, Potential_x_h]
        #Dh4[:, i_s]  = Potential_padded[i_s, Potential_z_h+8, Potential_x_h]
        #Dh5[:, i_s]  = Potential_padded[i_s, Potential_z_h+16, Potential_x_h]
        #Dh6[:, i_s]  = Potential_padded[i_s, Potential_z_h+32, Potential_x_h]
        #Dh7[:, i_s]  = Potential_padded[i_s, Potential_z_h+50, Potential_x_h]
        #L = torch.abs((nx -2*source_pos_points_x[i_s]))
        #l = torch.abs((Potential_x_2-Potential_x_1))
        #print(L, l)
        #dV = Potential_padded[i_s, Potential_z, Potential_x_1] - Potential_padded[i_s, Potential_z, Potential_x_2]
        #apparent_rho[i_s] = (torch.pi/2)*(((torch.log((L+l)/(L-l)))**(-1)))*dV/I_current
    #Dv = torch.cat((Dv1, Dv2, Dv3, Dv4, Dv5, Dv6, Dv7, Dv8, Dv9, Dv10, Dv11, Dv12 ), dim=1)
    #Dh = torch.cat((Dh1, Dh2, Dh3, Dh4, Dh5, Dh6, Dh7), dim=1)
    Dv = Dv1
    Dh = Dh1
    return Dv, Dh

def get_D_wenner_surface_horizontal(Potential_padded,  source_pisition_used_in_modeling):
    D1= torch.zeros(Potential_padded.shape[0])
    D2= torch.zeros(Potential_padded.shape[0])
    D3= torch.zeros(Potential_padded.shape[0], Potential_padded.shape[1])
    print("this is the value of vertical profile", Potential_padded.shape[1]/2)
    n_source = Potential_padded.shape[0]
    
    apparent_rho = torch.zeros(Potential_padded.shape[0])
    for s_i in range(n_source):
        if s_i < n_source/2:
            pos_neg_dist = torch.abs(source_pisition_used_in_modeling[s_i][3] - source_pisition_used_in_modeling[s_i][1])
            pos_start_x = source_pisition_used_in_modeling[s_i][1]

            D1[s_i] = Potential_padded[s_i, source_pisition_used_in_modeling[s_i][0], (pos_start_x + pos_neg_dist/3).to(torch.int64)]
            D2[s_i] = Potential_padded[s_i, source_pisition_used_in_modeling[s_i][0], (pos_start_x + 2*pos_neg_dist/3).to(torch.int64)]
            D3[s_i, : ] = Potential_padded[s_i, :, int((Potential_padded.shape[1]/2))]
        '''
        else:
            pos_neg_dist = torch.abs(source_pisition_used_in_modeling[s_i][3] - source_pisition_used_in_modeling[s_i][1])
            pos_start_x = source_pisition_used_in_modeling[s_i][1]

            D1[s_i] = Potential_padded[s_i, source_pisition_used_in_modeling[s_i][0], (pos_start_x - pos_neg_dist/3).to(torch.int64)]
            D2[s_i] = Potential_padded[s_i, source_pisition_used_in_modeling[s_i][0], (pos_start_x - 2*pos_neg_dist/3).to(torch.int64)]
            D3[s_i, : ] = Potential_padded[s_i, :, int((Potential_padded.shape[1]/2))]
        '''

    return D1, D2, D3, apparent_rho


