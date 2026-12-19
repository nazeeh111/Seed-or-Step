// Paired one-hidden-layer networks on a shared minibatch stream.
// All mutable state (including the batch schedule) belongs to the caller.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr int H = 12;
void forward(const double* x, const double* model, double* hidden,
             double* logits, int d, int k) {
  const double* output = model + (d+1)*H;
  std::copy(model+d*H,model+(d+1)*H,hidden);
  for(int i=0;i<d;i++)
    for(int h=0;h<H;h++) hidden[h] += x[i]*model[i*H+h];
  for(int h=0;h<H;h++) hidden[h]=std::max(0.,hidden[h]);
  std::copy(output+H*k,output+(H+1)*k,logits);
  for(int h=0;h<H;h++)
    for(int j=0;j<k;j++) logits[j] += hidden[h]*output[h*k+j];
}
}

// Return success only after all requested SGD updates and the accuracy count.
// The last rows of X are validation only. Batches contain training rows only.
extern "C" int learn(const double* X, const int* y, int train, int valid,
                     int d, int k, const int* batch, int size, int steps,
                     double* model, double* velocity, double lr, double momentum) {
  const int off=(d+1)*H, np=off+(H+1)*k;
  double hidden[H];
  std::vector<double> out(k),grad(np);
  for(int t=0;t<steps;t++) {
    std::fill(grad.begin(),grad.end(),0.);
    for(int b=0;b<size;b++) {
      int a=batch[t*size+b];
      if(a<0 || a>=train || y[a]<0 || y[a]>=k) return -1;
      const double* x=X+a*d;
      forward(x,model,hidden,out.data(),d,k);
      double top=*std::max_element(out.begin(),out.end()),sum=0.;
      for(double& z:out) {z=std::exp(z-top);sum+=z;}
      for(double& z:out) z/=sum;
      out[y[a]]-=1;
      for(int j=0;j<k;j++) grad[off+H*k+j]+=out[j];
      double dh[H]={};
      for(int h=0;h<H;h++) {
        if(hidden[h]<=0) continue;
        for(int j=0;j<k;j++){
          grad[off+h*k+j]+=out[j]*hidden[h];
          dh[h]+=model[off+h*k+j]*out[j];
        }
        grad[d*H+h]+=dh[h];
      }
      for(int i=0;i<d;i++)
        for(int h=0;h<H;h++) grad[i*H+h]+=x[i]*dh[h];
    }
    for(int i=0;i<np;i++) {
      velocity[i]=momentum*velocity[i]+grad[i]/size;
      model[i]-=lr*velocity[i];
    }
  }
  for(int i=0;i<np;i++) if(!std::isfinite(model[i])) return -1;
  int correct=0;
  for(int i=train;i<train+valid;i++) {
    forward(X+i*d,model,hidden,out.data(),d,k);
    if(std::max_element(out.begin(),out.end())-out.begin()==y[i]) correct++;
  }
  return correct;
}
