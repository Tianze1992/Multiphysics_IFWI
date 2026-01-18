import torch

def get_A_5(sigma, h):
    nz, nx = sigma.shape
    N_A1_x = nx - 2
    N_A1_z = nz - 1
    NN_A1 = N_A1_x * N_A1_z  # Correct matrix size
    print(NN_A1)
    
    # Preallocate tensors
    A_P = torch.zeros(NN_A1, dtype=torch.float32)
    A_W = torch.zeros(NN_A1, dtype=torch.float32)
    A_S = torch.zeros(NN_A1, dtype=torch.float32)
    A_E = torch.zeros(NN_A1, dtype=torch.float32)
    A_N = torch.zeros(NN_A1, dtype=torch.float32)
    
    counter = 0
    for i in range(0, nz-1): # Looping through vertical direction
        for j in range(1, nx-1):# Looping through horizontal direction
            if i==0 and j==1:
                #print("I am in First point of horizontal layer    ", i,j)
                sigma_fiction = sigma[i+1,j] # First point of horizontal layer
                A_P[counter] =  2 * sigma[i,j] / h**2 + (sigma[i+1, j] + sigma_fiction + sigma[i, j+1] + sigma[i, j-1]) / (2 * h**2)
                A_E[counter] = -    (sigma[i,j] + sigma[i,j+1]) / (2 * h**2)
                A_S[counter] = -  2*(sigma[i,j] + sigma[i+1,j]) / (2 * h**2)
            elif i==0 and j==nx-2:
                #print("I am in Last point of horizontal layer    ", i,j)
                sigma_fiction = sigma[i+1,j] # Last point of horizontal layer
                A_P[counter] =  2 * sigma[i,j] / h**2 + (sigma[i+1, j] + sigma_fiction + sigma[i, j+1] + sigma[i, j-1]) / (2 * h**2)
                A_E[counter] =  0
                A_S[counter] = -2*(sigma[i,j] + sigma[i+1,j]) / (2 * h**2)
                A_W[counter-1] = -  (sigma[i,j] + sigma[i,j-1]) / (2 * h**2)
            elif i==0 and j!=1 and j!=nx-2: # Point of the horizontal layer
                #print("I am in Point of the horizontal layer    ", i,j)
                sigma_fiction = sigma[i+1,j]
                A_P[counter]        = 2 * sigma[i,j] / h**2 + (sigma[i+1, j] + sigma_fiction + sigma[i, j+1] + sigma[i, j-1]) / (2 * h**2)
                A_E[counter]        = -    (sigma[i,j] + sigma[i,j+1]) / (2 * h**2)
                A_S[counter]        = -2  *(sigma[i,j] + sigma[i+1,j]) / (2 * h**2)
                A_W[counter-1]      = -    (sigma[i,j] + sigma[i,j-1]) / (2 * h**2)
            
            elif j==1 and i!=0 and i!=nz-2: # Vertical points on the left boundary
                #print("I am in Vertical points on the left boundary    ", i,j)
                A_E[counter]        = -2*(sigma[i,j] + sigma[i,j+1])/(2*h**2)
                A_W[counter-1]      = 0
                A_S[counter]        = - (sigma[i+1,j] + sigma[i,j])/(2*h**2)
                A_N[counter-(nx-2)] = -  (sigma[i-1,j] + sigma[i,j])/(2*h**2)
                A_P[counter] =2*sigma[i,j]/h**2 + (sigma[i+1, j] + sigma[i-1, j] + sigma[i, j+1]+ sigma[i, j-1])/(2*h**2)
            elif j==nx-2 and i!=0 and i!=nz-2: # Vertical points on the right boundary  
                #print("I am in Vertical points on the right boundary    ", i,j)
                A_E[counter] = 0
                A_W[counter-1]      =  -2*(sigma[i,j] + sigma[i,j-1])/(2*h**2)
                A_S[counter]        =    -(sigma[i+1,j] + sigma[i,j])/(2*h**2)
                A_N[counter-(nx-2)] =    -(sigma[i-1,j] + sigma[i,j])/(2*h**2)
                A_P[counter] =2*sigma[i,j]/h**2 + (sigma[i+1, j] + sigma[i-1, j] + sigma[i, j+1]+ sigma[i, j-1])/(2*h**2)
            elif j==1 and i==nz-2: # Vertical 1 points on the lower left boundary  
                #print("I am in Vertical points on the right boundary    ", i,j)
                A_E[counter] =    -2*(sigma[i,j] + sigma[i,j+1])/(2*h**2)
                A_W[counter-1]      =  0
                A_S[counter]        =   0 
                A_N[counter-(nx-2)] =    -2*(sigma[i-1,j] + sigma[i,j])/(2*h**2)
                A_P[counter] =2*sigma[i,j]/h**2 + (sigma[i+1, j] + sigma[i-1, j] + sigma[i, j+1]+ sigma[i, j-1])/(2*h**2)
            elif j==nx-2 and i==nz-2: # Vertical 1 points on the lower left boundary  
                #print("I am in Vertical points on the right boundary    ", i,j)
                A_E[counter]        =    0
                A_W[counter-1]      =  2*(sigma[i,j-1] + sigma[i,j])/(2*h**2)
                A_S[counter]        =  0
                A_N[counter-(nx-2)] =   2*(sigma[i-1,j] + sigma[i,j])/(2*h**2)
                A_P[counter] =2*sigma[i,j]/h**2 + (sigma[i+1, j] + sigma[i-1, j] + sigma[i, j+1]+ sigma[i, j-1])/(2*h**2)
            else:
                #print("I am in else",i,j)
                A_E[counter]        = -(sigma[i,j] + sigma[i,j+1])/(2*h**2) 
                A_W[counter-1]      = -(sigma[i,j] + sigma[i,j-1])/(2*h**2) 
                A_S[counter]        = -(sigma[i+1,j] + sigma[i,j])/(2*h**2) 
                A_N[counter-(nx-2)] = -(sigma[i-1,j] + sigma[i,j])/(2*h**2) 
                A_P[counter] = 2*sigma[i,j]/h**2 + (sigma[i+1, j] + sigma[i-1, j] + sigma[i, j+1]+ sigma[i, j-1])/(2*h**2)
            counter = counter+1
    
    padding_tensor_S  = torch.zeros(nx-2)
    padding_tensor_E  = torch.zeros(1)

    A_S_padded = torch.cat((padding_tensor_S, A_S), dim=0)
    A_S_padded = A_S_padded[:-(nx-2)]
    #print(A_S_padded.shape)
    A_E_padded = torch.cat((padding_tensor_E, A_E), dim=0)
    A_E_padded = A_E_padded[:-1]
    #print(A_E_padded.shape)
    #diags = torch.stack([A_N, A_W, A_P, A_E_padded, A_S_padded])
    diags = torch.stack([A_N, A_W, A_P, A_E, A_S])
    diags = diags
    #print("A_N", A_N)
    #print("A_W", A_W)
    #print("A_P", A_P)
    #print("A_E", A_E)
    #print("A_S", A_S)
    offsets = torch.tensor([-(nx-2), -1, 0, 1, (nx-2)])
    #A = torch.sparse.spdiags(diags, offsets, (NN_A1, NN_A1)).to_dense()
    A = spdiags_torch(diags, offsets, NN_A1)

    return A

import torch

def spdiags_torch(diags, offsets, size):
    """PyTorch 实现的 spdiags 确保尺寸匹配"""
    matrix = torch.zeros(size, size, dtype=diags[0].dtype, device=diags[0].device)
    for diag, offset in zip(diags, offsets):
        diag_len = size - abs(offset)
        
        # 调整 diag 长度，使其匹配 diag_len
        if len(diag) > diag_len:
            diag = diag[:diag_len]  # 截取
        elif len(diag) < diag_len:
            diag = torch.cat([diag, torch.zeros(diag_len - len(diag), dtype=diag.dtype, device=diag.device)])
        
        # 插入对角线
        if offset < 0:
            matrix[-offset:, :diag_len] += torch.diag(diag)
        elif offset > 0:
            matrix[:diag_len, offset:] += torch.diag(diag)
        else:
            matrix[:diag_len, :diag_len] += torch.diag(diag)
    
    return matrix

