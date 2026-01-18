import torch
def get_S_5_Schlumberger(sigma, source_pos_points_z, source_pos_points_x, I_current, h):
    '''
    function input
        source_pos_point_z ------> list of int current electode depth
        source_pos_point_x ------> list of int current electode Distance
        pos_neg_disntance  ------> float postive negative grid distance
        I_current          ------> float electric current
        h                  ------> model grid length must be uniform 
    '''
    nz, nx = sigma.shape
    N = (nz-1)*(nx-2)
    n_source = source_pos_points_z.shape[0]
    print("The total number of the source is ", n_source)
    assert source_pos_points_z.shape == source_pos_points_x.shape, "Houston we've got a problem number of sourse in z and x direction are different"
    S = torch.zeros(N, n_source)
    for s_i in range(n_source):
        source_pos_point_z = source_pos_points_z[s_i]
        source_pos_point_x = source_pos_points_x[s_i]
        source_neg_point_z = source_pos_points_z[s_i]
        source_neg_point_x = (nx /2 + (nx-2*source_pos_points_x[s_i])/2).to(torch.int64)
        if source_neg_point_x<=nx-2 and source_pos_point_z==0:
            S_i = torch.zeros(nz-1, nx-2)
            S_i[source_pos_point_z, source_pos_point_x-1] = 2*I_current/(h**2)
            S_i[source_neg_point_z, source_neg_point_x-1] = -2*I_current/(h**2)
            S_v = S_i.reshape((nx-2)*(nz-1), 1)
            S[:,s_i] = S_v.squeeze()
        elif source_neg_point_x<=nx-2:
            S_i = torch.zeros(nz-1, nx-2)
            S_i[source_pos_point_z, source_pos_point_x-1] = 2*I_current/(h**2)
            S_i[source_neg_point_z, source_neg_point_x-1] = -2*I_current/(h**2)
            S_v = S_i.reshape((nx-2)*(nz-1), 1)
            S[:,s_i] = S_v.squeeze()

    return S

def get_S_5_Schlumberger_vertical(sigma, source_pos_points_z, source_pos_points_x, I_current, h):
    '''
    function input
        source_pos_point_z ------> list of int current electode depth
        source_pos_point_x ------> list of int current electode Distance
        pos_neg_disntance  ------> float postive negative grid distance
        I_current          ------> float electric current
        h                  ------> model grid length must be uniform 
    '''
    nz, nx = sigma.shape
    N = (nz-1)*(nx-2)
    z_max = 50
    n_source = source_pos_points_z.shape[0]
    print("The total number of the source is ", n_source)
    assert source_pos_points_z.shape == source_pos_points_x.shape, "Houston we've got a problem number of sourse in z and x direction are different"
    S = torch.zeros(N, n_source)
    for s_i in range(n_source):
        source_pos_point_z = source_pos_points_z[s_i]
        source_pos_point_x = source_pos_points_x[s_i]
        source_neg_point_z = (z_max /2 + (z_max-2*source_pos_points_z[s_i])/2).to(torch.int64)
        source_neg_point_x = source_pos_points_x[s_i]
        if source_pos_point_z!=0:
            S_i = torch.zeros(nz-1, nx-2)
            S_i[source_pos_point_z, source_pos_point_x-1] = I_current/(h**2)
            S_i[source_neg_point_z, source_neg_point_x-1] = -I_current/(h**2)
            S_v = S_i.reshape((nx-2)*(nz-1), 1)
            S[:,s_i] = S_v.squeeze()


    return S

def get_S_5_Schlumberger_V_plus_walk_away(sigma,  source_pos_points_z_v, source_pos_points_x_v, source_pos_points_z_h, source_pos_points_x_h,  I_current, h):
    
    #function input
    #    source_pos_point_z ------> list of int current electode depth
    #    source_pos_point_x ------> list of int current electode Distance
    #    pos_neg_disntance  ------> float postive negative grid distance
    #    I_current          ------> float electric current
    #    h                  ------> model grid length must be uniform 
    
    nz, nx = sigma.shape
    N = (nz-1)*(nx-2)
    z_max = 50
    n_source_v = source_pos_points_z_v.shape[0]
    print("The total number of the source is ", n_source_v)
    assert source_pos_points_z_v.shape == source_pos_points_x_v.shape, "Houston we've got a problem number of sourse in z and x direction are different"
    S_1 = torch.zeros(N, n_source_v)
    for s_i in range(n_source_v):
        source_pos_point_z = source_pos_points_z_v[s_i]
        source_pos_point_x = source_pos_points_x_v[s_i]
        source_neg_point_z = (z_max /2 + (z_max-2*source_pos_points_z_v[s_i])/2).to(torch.int64)
        source_neg_point_x = source_pos_points_x_v[s_i]
        if source_pos_point_z!=0:
            S_i = torch.zeros(nz-1, nx-2)
            S_i[source_pos_point_z, source_pos_point_x-1] = I_current/(h**2)
            S_i[source_neg_point_z, source_neg_point_x-1] = -I_current/(h**2)
            S_v = S_i.reshape((nx-2)*(nz-1), 1)
            S_1[:,s_i] = S_v.squeeze()

    n_source_h = source_pos_points_z_h.shape[0]
    print("The total number of the source is ", n_source_h)
    assert source_pos_points_z_h.shape == source_pos_points_x_h.shape, "Houston we've got a problem number of sourse in z and x direction are different"
    S_2 = torch.zeros(N, n_source_h)
    for s_i in range(n_source_h):
        source_pos_point_z = source_pos_points_z_h[s_i]
        source_pos_point_x = source_pos_points_x_h[s_i]
        source_neg_point_z = source_pos_points_z_h[s_i]
        source_neg_point_x = (nx /2 + (nx-2*source_pos_points_x_h[s_i])/2).to(torch.int64)
        if source_neg_point_x<=nx-2 and source_pos_point_z==0:
            S_i = torch.zeros(nz-1, nx-2)
            S_i[source_pos_point_z, source_pos_point_x-1] = 2*I_current/(h**2)
            S_i[source_neg_point_z, source_neg_point_x-1] = -2*I_current/(h**2)
            S_v = S_i.reshape((nx-2)*(nz-1), 1)
            S_2[:,s_i] = S_v.squeeze()

    S = torch.cat((S_1, S_2), dim=1)


    return S


def get_S_5_Dipole_Dipole_V(sigma,  source_pos_points_z_v, source_pos_points_x_v, pos_neg_distance, I_current, h):
    
    #function input
    #    source_pos_point_z ------> list of int current electode depth
    #    source_pos_point_x ------> list of int current electode Distance
    #    pos_neg_disntance  ------> float postive negative grid distance
    #    I_current          ------> float electric current
    #    h                  ------> model grid length must be uniform 
    
    nz, nx = sigma.shape
    N = (nz-1)*(nx-2)
    z_max = 50
    n_source_v = source_pos_points_z_v.shape[0]
    print("The total number of the source is ", n_source_v)
    assert source_pos_points_z_v.shape == source_pos_points_x_v.shape, "Houston we've got a problem number of sourse in z and x direction are different"
    S_1 = torch.zeros(N, n_source_v)
    for s_i in range(n_source_v):
        source_pos_point_z = source_pos_points_z_v[s_i]
        source_pos_point_x = source_pos_points_x_v[s_i]
        source_neg_point_z = source_pos_points_z_v[s_i] + pos_neg_distance
        source_neg_point_x = source_pos_points_x_v[s_i]
        if source_neg_point_z<nz-1:
            #print("this is the value of source_pos_point_z", source_pos_point_z)
            #print("this is the value of source_pos_point_x", source_pos_point_x)
            S_i = torch.zeros(nz-1, nx-2)
            S_i[source_pos_point_z, source_pos_point_x-1] = 2*I_current/(h**2)
            S_i[source_neg_point_z, source_neg_point_x-1] = -2*I_current/(h**2)
            S_v = S_i.reshape((nx-2)*(nz-1), 1)
            S_1[:,s_i] = S_v.squeeze()
    S = S_1
    return S


def get_S_5_vertical_profile(sigma, source_pos_points_z, source_pos_points_x, source_neg_points_z, source_neg_points_x, I_current, h):
    '''
    function input
        source_pos_point_z ------> list of int current electode depth
        source_pos_point_x ------> list of int current electode Distance
        pos_neg_disntance  ------> float postive negative grid distance
        I_current          ------> float electric current
        h                  ------> model grid length must be uniform 
    '''
    nz, nx = sigma.shape
    N = (nz-1)*(nx-2)
    n_source = source_pos_points_z.shape[0]
    print("The total number of the source is ", n_source)
    assert source_pos_points_z.shape == source_pos_points_x.shape, "Houston we've got a problem number of sourse in z and x direction are different"
    S = torch.zeros(N, n_source)
    for s_i in range(n_source):
        source_pos_point_z = source_pos_points_z[s_i]
        source_pos_point_x = source_pos_points_x[s_i]
        source_neg_point_z = source_neg_points_z[s_i]
        source_neg_point_x = source_neg_points_x[s_i]
        if source_neg_point_x<=nx-2 and source_pos_point_z==0:
            S_i = torch.zeros(nz-1, nx-2)
            S_i[source_pos_point_z, source_pos_point_x-1] = 2*I_current/(h**2)
            S_i[source_neg_point_z, source_neg_point_x-1] = -2*I_current/(h**2)
            S_v = S_i.reshape((nx-2)*(nz-1), 1)
            S[:,s_i] = S_v.squeeze()
        elif source_neg_point_x<=nx-2:
            S_i = torch.zeros(nz-1, nx-2)
            S_i[source_pos_point_z, source_pos_point_x-1] = 4*I_current/(h**2)
            S_i[source_neg_point_z, source_neg_point_x-1] = -4*I_current/(h**2)
            S_v = S_i.reshape((nx-2)*(nz-1), 1)
            S[:,s_i] = S_v.squeeze()

    return S 






    
def get_S_5_wenner_surface_horizontal(sigma, source_pos_points_z, source_pos_points_x, pos_neg_distance_list, I_current, h):
    '''
    Only used for surface wenner acquisition
    '''
    nz, nx = sigma.shape
    N = (nz-1)*(nx-2)
    n_source = source_pos_points_z.shape[0]
    assert source_pos_points_z.shape == source_pos_points_x.shape, "Houston we've got a problem number of sourse in z and x direction are different"
    S_list  = []
    source_pisition_used_in_modeling = []
    for iii, pos_neg_distance in enumerate(pos_neg_distance_list):
        for s_i in range(n_source):
            source_pos_point_z = source_pos_points_z[s_i]
            source_pos_point_x = source_pos_points_x[s_i]
            source_neg_point_z = source_pos_points_z[s_i]
            source_neg_point_x = source_pos_points_x[s_i] + pos_neg_distance
            if source_neg_point_x < nx-2:
                S_i = torch.zeros(nz-1, nx-2)
                S_i[source_pos_point_z, source_pos_point_x-1] = 2*I_current/(h**2)
                S_i[source_neg_point_z, source_neg_point_x-1] = -2*I_current/(h**2)
                S_v = S_i.reshape((nx-2)*(nz-1), 1)
                S_list.append(S_v)
                source_pisition_used_in_modeling.append([source_pos_point_z, source_pos_point_x-1, source_neg_point_z, source_neg_point_x-1])
        '''
        for s_i in range(n_source):
            source_pos_point_z = source_pos_points_z[s_i]
            source_pos_point_x = -source_pos_points_x[s_i]
            source_neg_point_z = source_pos_points_z[s_i]
            source_neg_point_x = source_pos_point_x - pos_neg_distance
            if source_neg_point_x > -(nx-2):
                S_i = torch.zeros(nz-1, nx-2)
                S_i[source_pos_point_z, source_pos_point_x-1] = 2*I_current/(h**2)
                S_i[source_neg_point_z, source_neg_point_x-1] = -2*I_current/(h**2)
                S_v = S_i.reshape((nx-2)*(nz-1), 1)
                S_list.append(S_v)
                source_pisition_used_in_modeling.append([source_pos_point_z, source_pos_point_x-1, source_neg_point_z, source_neg_point_x-1])
        '''
        S = torch.stack(S_list).squeeze().permute(1,0)
    return S, source_pisition_used_in_modeling
