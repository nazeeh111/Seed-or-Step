// Three-bin numerical accelerator for the reference solver in seedstep/solver.py.
// Inputs are *forecasts*, costs and thresholds only. There is no training data here.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using Vec = std::array<double,3>;
struct Choice { double bet=0,price=0,growth=0,prob=0; Vec p{},z{}; };

struct Cell {
  double weight;
  Vec q;
  double logmean(double a, double bet) const {
    return q[0]*std::log(a)+q[1]*std::log(a+bet/2)+q[2]*std::log(a+bet);
  }
  double inv(double a, double bet) const {
    return q[0]/a+q[1]/(a+bet/2)+q[2]/(a+bet);
  }
  double slope(double a, double bet, double t) const {
    return -q[0]*t/a+q[1]*(.5-t)/(a+bet/2)+q[2]*(1-t)/(a+bet);
  }
  double reserve(double a, double bet, double p) const {
    if(p==1) return 0;
    if(bet==0) return 1-p;
    double lo=0,hi=a;
    for(int i=0;i<41;i++) {
      double z=(lo+hi)*.5;
      if(1-p>p*z*inv(a-z,bet)) lo=z;
      else hi=z;
    }
    return (hi+lo)/2;
  }
  // The price cutoff for full extension is lambda >= 1/(u+t).
  void root(double h, double& u, double& v) const {
    double lo=-65.,hi=20.;
    for(int i=0;i<39;i++) {
      double x=(lo+hi)*.5;
      u=std::exp(x);
      double gap=q[0]*x+q[1]*std::log(u+.5)+q[2]*std::log(u+1)+std::log(inv(u,1));
      if(gap>h) lo=x;
      else hi=x;
    }
    v=(.5*q[1]/(u+.5)+q[2]/(u+1))/inv(u,1);
  }
};

struct Problem {
  Cell cell[3];
  double t,cut;
  Choice full;
  Problem(const double* a,double target):t(target) {
    for(int x=0;x<3;x++) cell[x]={a[x],{a[3+3*x],a[4+3*x],a[5+3*x]}};
    full=profile({1,1,1});
    cut=1e20;
    for(auto& r:cell) {
      double a0=1-full.bet*t;
      cut=std::min(cut,r.logmean(a0,full.bet)+std::log(r.inv(a0,full.bet)));
    }
  }

  Choice profile(Vec p, double imposed=-1.) const {
    Choice sol;
    sol.p=p;
    double lo=0,hi=(1-1.e-11)/t;
    for(int i=0;imposed<0 && i<39;i++) {
      double bet=(hi+lo)*.5,a=1-bet*t,slope=0;
      for(int x=0;x<3;x++){
        const auto& r=cell[x];
        double z=r.reserve(a,bet,p[x]);
        slope+=r.weight*p[x]*r.slope(a-z,bet,t);
      }
      if(slope>0) lo=bet;
      else hi=bet;
    }
    sol.bet=imposed>=0?imposed:(lo<1e-10?0:(hi+lo)*.5);
    for(int x=0;x<3;x++) {
      const auto& r=cell[x];
      double a=1-sol.bet*t;
      double z=sol.z[x]=r.reserve(a,sol.bet,p[x]);
      double val=p[x]*(r.logmean(a-z,sol.bet)-std::log(p[x]));
      if(p[x]<1) val+=(1-p[x])*std::log(z/(1-p[x]));
      sol.growth+=r.weight*val;
      sol.prob+=r.weight*p[x];
    }
    return sol;
  }

  Choice stage(double h) const {
    if(full.bet==0 || h<=cut+2e-12) {
      auto sol=full;
      sol.price=h;
      return sol;
    }
    Choice sol;
    sol.price=h;
    Vec u{},v{};
    double slope0=0;
    for(int x=0;x<3;x++) {
      cell[x].root(h,u[x],v[x]);
      slope0+=cell[x].weight*(v[x]-t);
    }
    if(slope0<=1.e-11) {
      sol.z={1,1,1};
      return sol;
    }
    double lo=0,hi=(1-1.e-11)/t;
    for(int i=0;i<39;i++) {
      double bet=(lo+hi)*.5,a=1-bet*t,g=0;
      for(int x=0;x<3;x++){
        auto& r=cell[x];
        g+=r.weight*(bet*u[x]>=a?r.slope(a,bet,t):(v[x]-t)/(a+bet*v[x]));
      }
      if(g>0) lo=bet;
      else hi=bet;
    }
    double bet=sol.bet=(lo+hi)*.5;
    double a=1-bet*t;
    for(int x=0;x<3;x++) {
      const auto& r=cell[x];
      if(bet*u[x]>=a){
        sol.p[x]=1; sol.z[x]=0;
        sol.growth+=r.weight*r.logmean(a,bet);
      } else {
        sol.z[x]=a-bet*u[x];
        sol.p[x]=bet*(u[x]+v[x])/(a+bet*v[x]);
        // Very small conditional residuals may disappear in a - bet*u.
        // Price the implementable split, preserving positive outcome support.
        if(sol.z[x]>=a || sol.p[x]<0x1p-52) {
          sol.z[x]=std::min(sol.z[x],std::nextafter(a,0.));
          double z=sol.z[x], m=r.logmean(a-z,bet);
          double labeled=std::exp(m-h);
          double p=sol.p[x]=std::max(0x1p-52,labeled/(z+labeled));
          sol.growth+=r.weight*((1-p)*std::log(z/(1-p))+p*(m-std::log(p)));
        } else if(sol.p[x]>=1. || sol.z[x]<=0.) {
          sol.p[x]=1.; sol.z[x]=0.;
          sol.growth+=r.weight*r.logmean(a,bet);
        } else {
          sol.growth+=r.weight*(std::log(a+bet*v[x])+h*sol.p[x]);
        }
      }
      sol.prob+=r.weight*sol.p[x];
    }
    return sol;
  }

  Choice rate(int c,int d) const {
    auto sol=full;
    for(int i=0;i<32;i++){
      double r=sol.growth/(c+d*sol.prob);
      auto candidate=stage(r*d);
      if(candidate.bet==0) return sol;
      sol=candidate;
      if(sol.growth/(c+d*sol.prob)<=r+2e-13) break;
    }
    return sol;
  }

  Choice finite(int c,int d,int b) const {
    if(full.bet==0) return full;
    std::vector<double> V(b+1,0.);
    Choice sol;
    double old=-1;
    // G(h) is 1-Lipschitz. Reuse a solution only at numerical convergence.
    for(int j=c+d;j<=b;j++){
      double h=V[j-c]-V[j-c-d];
      if(std::abs(h-old)>2e-12) { sol=stage(h); old=h; }
      V[j]=V[j-c]+std::max(0.,sol.growth-h*sol.prob);
    }
    return sol;
  }
};
} // namespace

extern "C" void solve(const double* law,double t,int c,int d,int b,int method,
                      const double* args,double* out) {
  Problem prob(law,t);
  Choice s;
  switch(method) {
    case 0: s=prob.full; break;
    case 1: s=prob.finite(c,d,b); break;
    case 2: s=prob.rate(c,d); break;
    case 3: s=prob.profile({args[0],args[1],args[2]},args[3]); break;
    default: s=prob.stage(args[0]);
  }
  out[0]=s.bet; out[1]=s.growth; out[2]=s.price;
  for(int i=0;i<3;i++) {out[3+i]=s.p[i];out[6+i]=s.z[i];}
}
