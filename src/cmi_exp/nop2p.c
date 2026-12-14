/* LD_PRELOAD shim: cudaDeviceCanAccessPeer reports that no GPU can reach another's memory directly. PyTorch asks this before it
   enables peer access for a copy between two GPUs; told "no", it copies through host memory instead. For the exp-001 HF
   reference (Qwen3-Omni split over two GPUs with device_map="auto"), on a GPU pair whose driver reports peer access that does not
   work. It changes no computation, only how a tensor travels from one GPU to the other.
   Build: cc -shared -fPIC -O2 -o nop2p.so nop2p.c */
int cudaDeviceCanAccessPeer(int *canAccessPeer, int device, int peerDevice)
{
    (void)device;
    (void)peerDevice;
    if (canAccessPeer)
        *canAccessPeer = 0;
    return 0; /* cudaSuccess */
}
