// Receding-horizon posterior predictive search. Only imagined paths enter.
// The same random numbers are used to compare candidate policies.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
double uniform(uint64_t& z) {
  // SplitMix64. This stream is distinct from experimental and coin streams.
  z+=0x9e3779b97f4a7c15ULL;
  uint64_t r=z;
  r=(r^(r>>30))*0xbf58476d1ce4e5b9ULL;
  r=(r^(r>>27))*0x94d049bb133111ebULL;
  return double((r^(r>>31))>>11)*0x1.0p-53;
}
int draw(const double* p,uint64_t& state) {
  double u=uniform(state);
  return u<p[0]?0:(u<p[0]+p[1]?1:2);
}
}

extern "C" double rollout(const double* post,int sims,uint64_t random_seed,const double* props,
  const double* gain,const double* prior,int c,int d,int b,double cut,double cost_weight) {
  double score=0;
  for(int i=0;i<sims;i++) {
    const double* law=post+i*12;
    double m=0;
    for(int x=0;x<3;x++) m+=law[x]*(.5*law[4+3*x]+law[5+3*x]);
    int goal=m>.65?1:(m<.35?-1:0);
    double cur[4],peak[4];
    for(int k=0;k<4;k++){cur[k]=prior[k];peak[k]=prior[4+k];}
    int left=b;
    uint64_t state=random_seed^(0xc92b51024b591ebdULL*(i+1));
    int label=2;
    while(left>=c+d) {
      int x=draw(law,state);
      int y=draw(law+3+3*x,state);
      bool extend=uniform(state)<props[x];
      left-=c+(extend?d:0);
      const double* step=gain+4*(x*4+(extend?y:3));
      for(int k=0;k<4;k++){
        cur[k]+=step[k];
        peak[k]=std::max(peak[k],cur[k]);
      }
      if(peak[1]>=cut) {label=1;break;}
      if(peak[3]>=cut) {label=-1;break;}
      if(peak[0]>=cut && peak[2]>=cut){label=0;break;}
    }
    double progress=goal==1?peak[1]:(goal==-1?peak[3]:std::min(peak[0],peak[2]));
    score+=label==goal?1+cost_weight*left/b:(label==2?.025*progress/cut:-1.);
  }
  return score/sims;
}
