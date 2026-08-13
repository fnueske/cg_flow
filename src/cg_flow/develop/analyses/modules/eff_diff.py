from scipy import linalg, optimize
import numpy as np
import cg_flow.develop.analyses.modules.RFF as rf

def eff_diff(data):


    Omega = rf.sample_rff_gaussian(2, 100, 1)

    arg = np.dot(data.T, Omega)
    # M0 = np.hstack((np.cos(arg),np.sin(arg))) 

    D_v = np.concatenate((np.einsum("ij, gj -> ijg", Omega, -np.sin(arg)),np.einsum("ij, gj -> ijg", Omega, np.cos(arg))),axis=1)[0]
    
    D2_aux = np.concatenate((np.einsum("ij, gj -> ijg", Omega, -np.cos(arg)),np.einsum("ij, gj -> ijg", Omega, -np.sin(arg))),axis=1)

    D2_v = np.einsum("ej, ijg -> eijg", np.concatenate((Omega,Omega),axis=1), D2_aux)[0,0]

    gradV_v = 20 * (data[0] - 1) 

    gen_con = np.einsum('j,ij->ij',gradV_v, np.squeeze(D_v)) + np.squeeze(D2_v)

    a_loc = 2/data[0]**2

    a = np.linalg.norm(gen_con,axis=0)**2 # (m)
    b = 2 * np.einsum('ij,j->ij',gen_con, a_loc) # (2p,m)

    cross_term = np.einsum('ij,j->ij',np.squeeze(D_v), -4/data[0]**3)

    print(cross_term[:5,100])
    print(b[:5,100])
    
    coef, _, _, _ = linalg.lstsq(b.T,  a) 

    grad_phi_star = np.einsum('i,ij->j',coef, np.squeeze(D_v))
    lap_phi_star = np.einsum('i,ij->j',coef, np.squeeze(D2_v))

    gen_phi_star = gradV_v * grad_phi_star + lap_phi_star
    
    import matplotlib.pyplot as plt

    plt.figure()
    cc = plt.scatter(data[1], data[0], c=a_loc)
    plt.colorbar(cc)
    plt.tight_layout()
    plt.savefig(f'figures/lemon/lemon_a_loc.png')
    plt.close()

    plt.figure()
    cc = plt.scatter(data[1], data[0], c=gen_phi_star)
    plt.colorbar(cc)
    plt.tight_layout()
    plt.savefig(f'figures/lemon/lemon_gen_phis_tart.png')
    plt.close()

    
    return coef

def eff_diff_minimization(data):

    Omega = rf.sample_rff_gaussian(2, 100, 1)

    arg = np.dot(data.T, Omega)
    # M0 = np.hstack((np.cos(arg),np.sin(arg))) 

    D_v = np.concatenate((np.einsum("ij, gj -> ijg", Omega, -np.sin(arg)),np.einsum("ij, gj -> ijg", Omega, np.cos(arg))),axis=1)[0]
    D2_aux = np.concatenate((np.einsum("ij, gj -> ijg", Omega, -np.cos(arg)),np.einsum("ij, gj -> ijg", Omega, -np.sin(arg))),axis=1)
    D2_v = np.einsum("ej, ijg -> eijg", np.concatenate((Omega,Omega),axis=1), D2_aux)[0,0]
    gradV_v = 20 * (data[0] - 1) 
    a_loc = 2/data[0]**2

    def fun(x):
        D_v_n = np.einsum('i,ij->j', x, D_v)


        D2_v_n = np.einsum('i,ij->j', x, D2_v)

        gen_con = -gradV_v* np.squeeze(D_v_n) + np.squeeze(D2_v_n)

        # a = np.linalg.norm(gen_con)**2 # (m)
        # b = 2 * np.einsum('j,j->',gen_con, a_loc) # (2p,m)

        # cross_term = 2*np.einsum('j,j->',np.squeeze(D_v_n), 4/data[0]**3)
        # print(cross_term)
        # print(b)
        # exit()
        # return np.linalg.norm(a-cross_term)
        return np.linalg.norm(gen_con-a_loc)
        # return np.linalg.norm(a-b)
    
    res = optimize.minimize(fun, np.random.randn(Omega.shape[1]*2)) # , options={'maxiter':100}

    D_v_n = np.einsum('i,ij->j', res.x, D_v)


    D2_v_n = np.einsum('i,ij->j', res.x, D2_v)


    gen_con = -gradV_v* np.squeeze(D_v_n) + np.squeeze(D2_v_n)
    a_z = gen_con + a_loc
    
    print(np.mean(gen_con))
    print(a_z[:5])
    print(a_loc[:5])


    import matplotlib.pyplot as plt

    plt.figure()
    cc = plt.scatter(data[1], data[0], c=a_loc)
    plt.colorbar(cc)
    plt.tight_layout()
    plt.savefig(f'figures/lemon/lemon_a_loc.png')
    plt.close()

    plt.figure()
    cc = plt.scatter(data[1], data[0], c=a_z)
    plt.colorbar(cc)
    plt.tight_layout()
    plt.savefig(f'figures/lemon/lemon_a_z.png')
    plt.close()

    plt.figure()
    cc = plt.scatter(data[1], data[0], c=gen_con)
    plt.colorbar(cc)
    plt.tight_layout()
    plt.savefig(f'figures/lemon/lemon_a_gen.png')
    plt.close()