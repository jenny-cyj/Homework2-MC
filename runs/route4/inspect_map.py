from train import *
torch.set_num_threads(1)
net=trunk_net()
net.load_state_dict(torch.load(D/'trunk.pt',map_location='cpu',weights_only=True))
net.eval()
with torch.inference_mode():
    im=np.load(D/'val.npy')
    p=net(torch.tensor(im).permute(0,3,1,2).float()/255.).sigmoid()[:,0].numpy()
    for j,heat in enumerate(p):
        v,u=np.unravel_index(heat.argmax(),heat.shape)
        print(j,round(heat.max(),2),u,v,(heat>.6).sum())
