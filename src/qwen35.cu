// Qwen3.5-4B inference kernels. NVRTC, no SDK headers required.
typedef unsigned int U;
typedef unsigned short H;
#define KERNEL extern "C" __global__ void
#define LANE (threadIdx.x & 31)
#define WARP (threadIdx.x >> 5)

__device__ __forceinline__ float fp16(H s) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(s));
    return x;
}
__device__ __forceinline__ H bf16(float x) {
    U a = __float_as_uint(x);
    return (a + 32767u + ((a >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ float frombf(H x) { return __uint_as_float(U(x) << 16); }
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }
__device__ __forceinline__ float sum32(float val) {
    #pragma unroll
    for(int i=16; i; i/=2) val += __shfl_xor_sync(0xffffffff, val, i);
    return val;
}
__device__ __forceinline__ float sumb(float val) {
    __shared__ float parts[32];
    val = sum32(val);
    if(!LANE) parts[WARP] = val;
    __syncthreads();
    return sum32(LANE < (blockDim.x>>5) ? parts[LANE] : 0.f);
}

KERNEL embed(const int *meta, int stride, const U *w, int fmt, float *x, int dim) {
    int row=blockIdx.x, token=meta[row*stride];
    for(int i=threadIdx.x;i<dim;i+=blockDim.x) {
        int k=token*dim+i;
        float val;
        if(fmt==2) {
            const U *p=w+5*(k>>5);
            U data=p[(k>>3)&3], params=p[4];
            val=float((data>>((k&7)*4))&15)*fp16(params) + fp16(params>>16);
        } else val=fmt==1 ? frombf(((const H*)w)[k]) : ((const float*)w)[k];
        x[row*dim+i]=val;
    }
}

// One warp per output column. Reuse each decoded group across R input rows.
template<int R>
__device__ __forceinline__ void multiply(const float *x,const U *w,int fmt,float *out,
                                        int m,int n,int k,int add) {
    const int col=blockIdx.x*4+WARP, row=blockIdx.y*R;
    if(col>=n) return;
    float sums[R]={};
    if(fmt==2) {
        const U *base=w+col*(k/32*5);
        for(int j=LANE*8;j<k;j+=32*8) {
            const U *p=base+5*(j>>5);
            U data=p[(j>>3)&3], params=p[4];
            float scale=fp16(params), lo=fp16(params>>16);
            float weights[8];
            #pragma unroll
            for(int t=0;t<8;++t) {
                weights[t]=scale*float(data&15)+lo;
                data>>=4;
            }
            #pragma unroll
            for(int b=0;b<R;++b) {
                int rb=R==1 ? row : min(row+b,m-1);
                const float4 *ptr=(const float4*)(x+rb*k+j);
                float4 a=ptr[0], v=ptr[1];
                float acc=sums[b];
                acc+=a.x*weights[0];
                acc+=a.y*weights[1];
                acc+=a.z*weights[2];
                acc+=a.w*weights[3];
                acc+=v.x*weights[4];
                acc+=v.y*weights[5];
                acc+=v.z*weights[6];
                acc+=v.w*weights[7];
                sums[b]=acc;
            }
        }
    } else {
        for(int j=LANE;j<k;j+=32) {
            float val=fmt==1 ? frombf(((const H*)w)[col*k+j]) : ((const float*)w)[col*k+j];
            #pragma unroll
            for(int b=0;b<R;++b)
                if(R==1 || row+b<m) sums[b]+=x[(row+b)*k+j]*val;
        }
    }
    #pragma unroll
    for(int b=0;b<R;++b) {
        float val=sum32(sums[b]);
        int index=(row+b)*n+col;
        if(!LANE && row+b<m) out[index]=val+(add ? out[index] : 0.f);
    }
}
#define LINEAR(name,R) KERNEL name(const float*x,const U*w,int fmt,float*y,int m,int n,int k,int add) { multiply<R>(x,w,fmt,y,m,n,k,add); }
LINEAR(linear1,1)
LINEAR(linear2,2)
LINEAR(linear4,4)
LINEAR(linear8,8)

// Decode tile: reuse every 8-element input slice across several output columns.
// Lane-to-K mapping, FMA order and warp reduction match linear1..linear8.
template<int R,int C>
__device__ __forceinline__ void tile_mul(const float *x,const U *w,float *y,
                                        int m,int n,int k,int add) {
    const int row=blockIdx.y*R, col=(blockIdx.x*4+WARP)*C;
    float sums[C][R]={};
    for(int j=LANE*8;j<k;j+=256) {
        float4 x0[R],x1[R];
        #pragma unroll
        for(int r=0;r<R;r++) {
            const float4 *ptr=(const float4*)(x+min(m-1,row+r)*k+j);
            x0[r]=ptr[0];
            x1[r]=ptr[1];
        }
        #pragma unroll
        for(int c=0;c<C;c++) {
            const U *p=w+((col+c)*(k>>5)+(j>>5))*5;
            U word=p[(j>>3)&3],params=p[4];
            float q[8], lo=fp16(params>>16),scale=fp16(params);
            #pragma unroll
            for(int t=0;t<8;t++) {
                q[t]=lo+scale*float(word&15);
                word>>=4;
            }
            #pragma unroll
            for(int r=0;r<R;r++) {
                float val=sums[c][r];
                val+=x0[r].x*q[0];
                val+=x0[r].y*q[1];
                val+=x0[r].z*q[2];
                val+=x0[r].w*q[3];
                val+=x1[r].x*q[4];
                val+=x1[r].y*q[5];
                val+=x1[r].z*q[6];
                val+=x1[r].w*q[7];
                sums[c][r]=val;
            }
        }
    }
    #pragma unroll
    for(int c=0;c<C;c++) {
        #pragma unroll
        for(int r=0;r<R;r++) {
            float res=sum32(sums[c][r]);
            int index=(row+r)*n+col+c;
            if(!LANE && row+r<m) y[index]=res+(add ? y[index] : 0.f);
        }
    }
}
#define TILE(name,R,C) KERNEL name(const float*x,const U*w,float*y,int m,int n,int k,int add){tile_mul<R,C>(x,w,y,m,n,k,add);}
TILE(tile2,2,4)
TILE(tile3,3,4)
TILE(tile4,4,4)
TILE(tile8,8,2)

KERNEL rms_norm(const float *x, const float *w, float *y, int dim, float eps) {
    int start=blockIdx.x*dim;
    float sum=0;
    for(int i=threadIdx.x;i<dim;i+=blockDim.x) {
        float a=x[start+i];
        sum+=a*a;
    }
    float r=rsqrtf(sumb(sum)/dim+eps);
    for(int i=threadIdx.x;i<dim;i+=blockDim.x) y[start+i]=x[start+i]*r*(1.f+w[i]);
}
KERNEL swiglu(float *x,const float *up,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) x[i]=silu(x[i])*up[i];
}

// Meta rows: token, state slot, absolute position, physical page table.
KERNEL conv(float *x,const float *w,float *history,const int *meta,int stride,int len,
            int layer,int layers,int channels) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=channels) return;
    int row=blockIdx.y*len, slot=meta[row*stride+1];
    float *h=history+(slot*layers+layer)*3*channels+c;
    float a=h[0],b=h[channels],d=h[2*channels];
    const float *f=w+c*4;
    for(int t=0;t<len;t++) {
        int i=(row+t)*channels+c;
        float v=x[i];
        x[i]=silu(a*f[0]+b*f[1]+d*f[2]+v*f[3]);
        a=b; b=d; d=v;
    }
    h[0]=a; h[channels]=b; h[2*channels]=d;
}
KERNEL l2_qk(float *x,int channels,int heads) {
    int i=blockIdx.x;
    float *v=x+(i/(heads*2))*channels+(i%(heads*2))*128;
    float a=v[threadIdx.x];
    float scale=rsqrtf(sumb(a*a)+1.e-6f);
    v[threadIdx.x]=a*scale*(i%(2*heads)<heads ? 0.08838834764831845f : 1.f);
}
KERNEL decay_beta(float *a,float *b,const float *alog,const float *dt,int heads,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float x=a[i]+dt[i%heads];
    float soft=fmaxf(x,0.f)+log1pf(expf(-fabsf(x)));
    a[i]=expf(-expf(alog[i%heads])*soft);
    b[i]=sigmoid(b[i]);
}
// A warp owns one value component. S is stored transposed [V,K] for coalescing.
KERNEL delta_rule(const float *x,const float *decay,const float *beta,float *states,float *out,
                  const int *meta,int stride,int len,int layer,int layers,int hk,int hv) {
    const int row=blockIdx.y*len, slot=meta[row*stride+1];
    const int j=blockIdx.x*4+WARP, h=j/128, qh=h/(hv/hk), dim=(2*hk+hv)*128;
    float *p=states+((slot*layers+layer)*hv*128+j)*128+LANE;
    float s[4];
    #pragma unroll
    for(int i=0;i<4;i++) s[i]=p[i*32];
    for(int t=row;t<row+len;t++) {
        const float *q=x+t*dim+qh*128+LANE;
        float d=decay[t*hv+h], b=beta[t*hv+h], dot=0.f, k[4];
        #pragma unroll
        for(int i=0;i<4;i++) {
            k[i]=q[hk*128+i*32];
            s[i]*=d;
            dot+=s[i]*k[i];
        }
        float delta=b*(x[t*dim+2*hk*128+j]-sum32(dot)), y=0.f;
        #pragma unroll
        for(int i=0;i<4;i++) {
            s[i]+=delta*k[i];
            y+=s[i]*q[i*32];
        }
        y=sum32(y);
        if(!LANE) out[t*hv*128+j]=y;
    }
    #pragma unroll
    for(int i=0;i<4;i++) p[i*32]=s[i];
}
KERNEL gated_norm(float *x,const float *z,const float *w,float eps) {
    int i=blockIdx.x*128+threadIdx.x;
    float a=x[i];
    float r=rsqrtf(sumb(a*a)/128.f+eps);
    x[i]=a*r*w[threadIdx.x]*silu(z[i]);
}

__device__ __forceinline__ int idx(const int *row,int pos,int page) {
    return row[3+pos/page]*page+pos%page;
}
__device__ __forceinline__ void savekv(float *x,int i,float val,int bf) {
    if(bf) ((H*)x)[i]=bf16(val);
    else x[i]=val;
}
__device__ __forceinline__ float loadkv(const float *x,int i,int bf) {
    return bf ? frombf(((const H*)x)[i]) : x[i];
}
// Q and gate are interleaved by head. Rotate only the first 64 components.
KERNEL rope_write(float *q,const float *k,const float *v,const float *qw,const float *kw,
                  float *keys,float *values,const int *meta,int stride,int page,int hq,int hk,
                  float eps,int bf) {
    int t=blockIdx.x/(hq+hk), h=blockIdx.x%(hq+hk), i=threadIdx.x;
    bool query=h<hq;
    int base=query ? (t*hq+h)*512 : (t*hk+h-hq)*256;
    const float *x=query ? q+base : k+base;
    const float *w=query ? qw : kw;
    const int *row=meta+t*stride;
    int pos=row[2];
    float a=x[i];
    float r=rsqrtf(sumb(a*a)/256.f+eps);
    __shared__ float normalized[256];
    normalized[i]=a*r*(1.f+w[i]);
    __syncthreads();
    a=normalized[i];
    if(i<64) {
        float angle=pos*powf(1.e7f,-(i%32)/32.f);
        a=a*cosf(angle)+(i<32 ? -1.f : 1.f)*normalized[i^32]*sinf(angle);
    }
    if(query) q[base+i]=a;
    else {
        int offset=(idx(row,pos,page)*hk+h-hq)*256+i;
        savekv(keys,offset,a,bf);
        savekv(values,offset,v[base+i],bf);
    }
}

// Stream a causal softmax without allocating a scores matrix. Optional grouping
// lets multiple queries in a warp share each K,V load.
template<int G>
__device__ __forceinline__ void attend(const float *q,const float *keys,const float *values,
                     const int *meta,int stride,int page,int hq,int hk,float *out,int bf) {
    int warp=blockIdx.x*4+WARP;
    int t=warp/(hq/G), h=(warp%(hq/G))*G;
    const int *row=meta+t*stride;
    int pos=row[2], kh=h/(hq/hk);
    const float *base=q+(t*hq+h)*512+LANE;
    float query[G][8], y[G][8]={}, high[G], denom[G]={};
    #pragma unroll
    for(int g=0;g<G;g++) {
        high[g]=-3.402823e38f;
        #pragma unroll
        for(int i=0;i<8;i++) query[g][i]=base[g*512+i*32];
    }
    for(int j=0;j<=pos;j++) {
        int offset=(idx(row,j,page)*hk+kh)*256+LANE;
        float scores[G]={}, v[8];
        #pragma unroll
        for(int i=0;i<8;i++) {
            float key=loadkv(keys,offset+i*32,bf);
            v[i]=loadkv(values,offset+i*32,bf);
            #pragma unroll
            for(int g=0;g<G;g++) scores[g]+=query[g][i]*key;
        }
        #pragma unroll
        for(int g=0;g<G;g++) {
            float score=sum32(scores[g])*0.0625f;
            float next=fmaxf(high[g],score), a=expf(high[g]-next), b=expf(score-next);
            denom[g]=denom[g]*a+b;
            high[g]=next;
            #pragma unroll
            for(int i=0;i<8;i++) y[g][i]=y[g][i]*a+b*v[i];
        }
    }
    #pragma unroll
    for(int g=0;g<G;g++) {
        #pragma unroll
        for(int i=0;i<8;i++) out[(t*hq+h+g)*256+LANE+i*32]=
            y[g][i]/denom[g]*sigmoid(base[g*512+256+i*32]);
    }
}
#define ATTN(name,G) KERNEL name(const float*q,const float*k,const float*v,const int*meta,int stride,int p,int hq,int hk,float*out,int bf) { attend<G>(q,k,v,meta,stride,p,hq,hk,out,bf); }
ATTN(gqa1,1)
ATTN(gqa2,2)
ATTN(gqa4,4)

KERNEL top1(const float *x,int n,int *ids) {
    int tid=threadIdx.x, best=0;
    int invalid=0;
    float mx=-3.402823e38f;
    for(int i=tid;i<n;i+=blockDim.x) {
        float a=x[blockIdx.x*n+i];
        invalid |= !isfinite(a);
        if(a>mx) { mx=a; best=i; }
    }
    if(__syncthreads_or(invalid)) {
        if(!tid) ids[blockIdx.x]=-1;
        return;
    }
    __shared__ float vals[256];
    __shared__ int indices[256];
    vals[tid]=mx; indices[tid]=best;
    __syncthreads();
    for(int s=128;s;s/=2) {
        if(tid<s && (vals[tid+s]>vals[tid] ||
          (vals[tid+s]==vals[tid] && indices[tid+s]<indices[tid]))) {
            vals[tid]=vals[tid+s]; indices[tid]=indices[tid+s];
        }
        __syncthreads();
    }
    if(tid==0) ids[blockIdx.x]=indices[0];
}

// Decode-only split-KV path, one warp per (query head, history partition).
// Store the online softmax's unnormalised vector, running maximum and mass.
// Padding to 264 floats keeps successive vectors 32-byte aligned.
KERNEL gqa_part(const float *q,const float *keys,const float *values,const int *meta,
                int stride,int page,int hq,int hk,float *scratch,int bf,int parts) {
    int head=blockIdx.x*4+WARP, partition=blockIdx.y;
    const int *row=meta+(head/hq)*stride;
    int len=row[2]+1, start=len*partition/parts, end=len*(partition+1)/parts;
    int kh=(head%hq)/(hq/hk);
    const float *base=q+head*512+LANE;
    float query[8], result[8]={}, high=-3.402823e38f, mass=0.f;
    #pragma unroll
    for(int i=0;i<8;i++) query[i]=base[i*32];
    for(int j=start;j<end;j++) {
        int offset=(idx(row,j,page)*hk+kh)*256+LANE;
        float score=0.f, v[8];
        #pragma unroll
        for(int i=0;i<8;i++) {
            score+=query[i]*loadkv(keys,offset+i*32,bf);
            v[i]=loadkv(values,offset+i*32,bf);
        }
        score=sum32(score)*0.0625f;
        float next=fmaxf(high,score);
        float a=expf(high-next), b=expf(score-next);
        mass=mass*a+b;
        high=next;
        #pragma unroll
        for(int i=0;i<8;i++) result[i]=result[i]*a+v[i]*b;
    }
    float *dst=scratch+(head*parts+partition)*264;
    #pragma unroll
    for(int i=0;i<8;i++) dst[LANE+i*32]=result[i];
    if(!LANE) { dst[256]=high; dst[257]=mass; }
}

KERNEL gqa_merge(const float *q,const float *scratch,float *out,int parts) {
    const int head=blockIdx.x*4+WARP;
    const float *src=scratch+head*parts*264;
    float val[8]={}, high=-3.402823e38f, mass=0.f;
    for(int p=0;p<parts;p++) {
        const float *v=src+p*264;
        float other=v[257];
        if(other==0.f) continue;
        float next=fmaxf(high,v[256]);
        float a=expf(high-next), b=expf(v[256]-next);
        mass=mass*a+b*other;
        high=next;
        #pragma unroll
        for(int i=0;i<8;i++) val[i]=a*val[i]+b*v[LANE+i*32];
    }
    #pragma unroll
    for(int i=0;i<8;i++) {
        int d=LANE+i*32;
        out[head*256+d]=val[i]/mass*sigmoid(q[head*512+256+d]);
    }
}
