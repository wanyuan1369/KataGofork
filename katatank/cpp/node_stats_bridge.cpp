#include "upstream_tank_stats.hpp"
#include <array>
#include <cmath>
#include <memory>
#include <new>
#include <mutex>

namespace {
using namespace KataTankStats;
struct PlayerStats {
  int n;
  std::mutex lock;
  std::array<LeafNode,6> seats;
  explicit PlayerStats(int count):n(count) {}
};
}
extern "C" void* kt_stats_create(int n) {
  if(n!=2 && n!=4 && n!=6) return nullptr;
  try {return new PlayerStats(n);} catch(...) {return nullptr;}
}
extern "C" void kt_stats_delete(void* p) {delete static_cast<PlayerStats*>(p);}
extern "C" int kt_stats_append(void* p,int n,const double* values,double weight) {
  auto* s=static_cast<PlayerStats*>(p);
  if(!s || !values || n!=s->n || !std::isfinite(weight) || weight<=0 || !std::isfinite(weight*weight)) return -1;
  for(int i=0;i<6*n;i++)
    if(!std::isfinite(values[i])) return -1;
  for(int i=0;i<n;i++)
    if(!std::isfinite(values[6*i+5]*values[6*i+5])) return -1;
  // Keep a joint sample coherent across seats; each original stats block
  // retains its own acquire/release locking. No search concurrency claim.
  std::lock_guard<std::mutex> guard(s->lock);
  for(int i=0;i<n;i++) {
    const double* v=values+6*i;
    auto& node=s->seats[i];
    if(!std::isfinite(node.stats.weightSum.load()+weight) ||
       !std::isfinite(node.stats.weightSqSum.load()+weight*weight)) return -1;
    // Guard overflow of the original weighted numerator before mutation.
    const NodeStats old(node.stats);
    const double oldValues[]={old.winLossValueAvg,old.noResultValueAvg,old.scoreMeanAvg,old.scoreMeanSqAvg,old.leadAvg,old.utilityAvg,old.utilitySqAvg};
    const double newValues[]={v[0],v[1],v[2],v[3],v[4],v[5],v[5]*v[5]};
    for(int j=0;j<7;j++)
      if(!std::isfinite(oldValues[j]*old.weightSum+newValues[j]*weight)) return -1;
  }
  for(int i=0;i<n;i++) {
    const double* v=values+6*i;
    auto& node=s->seats[i];
    bool first=node.stats.visits.load()==0;
    if(addPrecomputedLeafValue(node,v[0],v[1],v[2],v[3],v[4],weight,v[5],first)!=0) return -1;
  }
  return 0;
}
extern "C" int kt_stats_snapshot(void* p,int seat,int64_t edgeVisits,double* out) {
  auto* s=static_cast<PlayerStats*>(p);
  if(!s || !out || seat<0 || seat>=s->n || edgeVisits<0) return -1;
  std::lock_guard<std::mutex> guard(s->lock);
  const auto& a=s->seats[seat].stats;
  const NodeStats v(a);
  out[0]=v.visits;out[1]=v.winLossValueAvg;out[2]=v.noResultValueAvg;
  out[3]=v.scoreMeanAvg;out[4]=v.scoreMeanSqAvg;out[5]=v.leadAvg;
  out[6]=v.utilityAvg;out[7]=v.utilitySqAvg;out[8]=v.weightSum;out[9]=v.weightSqSum;
  out[10]=a.getChildWeight(edgeVisits);out[11]=a.getChildWeightSq(edgeVisits);
  return 0;
}
