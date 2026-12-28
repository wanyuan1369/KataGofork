#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>
#include "upstream_tank_stats.hpp"
// Both exact upstream source slices compiled verbatim below. These stubs are
// intentionally limited to 2P unit win/loss utility; no Go board or score.
using KataTankStats::NodeStatsAtomic;
using Loc=int;
constexpr int P_WHITE=1;
struct SearchNode { NodeStatsAtomic stats; int nextPla=P_WHITE; };
struct SearchChildPointer {
 const SearchNode* child;int64_t edge;Loc loc;
 const SearchNode* getIfAllocated() const {return child;}
 int64_t getEdgeVisits() const {return edge;}
 Loc getMoveLocRelaxed() const {return loc;}
};
struct Params {
 double winLossUtilityFactor=1.,staticScoreUtilityFactor=0.,dynamicScoreUtilityFactor=0.;
 double lcbStdevs=5.,minVisitPropForLCB=.15;
 bool useLcbForSelection=false,useNonBuggyLcb=true;
};
struct Search {
 Params searchParams;
 // Only supported when both score factors and ending bonus are explicitly zero.
 double getEndingWhiteScoreBonus(const SearchNode&,Loc) const {return 0.;}
 double getScoreUtilityDiff(double,double,double) const {return 0.;}
 void getSelfUtilityLCBAndRadiusZeroVisits(double&,double&) const;
 void getSelfUtilityLCBAndRadius(const SearchNode&,const SearchNode*,int64_t,Loc,double&,double&) const;
 void post(const SearchNode& node,const std::vector<SearchChildPointer>& children,
   double* playSelectionValues,double nonLCBBestChildWeight,
   bool alwaysComputeLcb,bool neverUseLcb,double* lcbBuf,double* radiusBuf) const {
   const int numChildren=(int)children.size();
#include "lcb_selection.inc"
 }
};
#include "lcb_helpers.inc"
extern "C" {
struct KTStats {
 int64_t visits,edgeVisits;
 double weightSum,weightSqSum,utilityAvg,utilitySqAvg,scoreMeanAvg,scoreMeanSqAvg;
};
int kt_lcb_apply(int n,const KTStats* input,const double* values,double nonbest,double stdev,double minprop,
 int enabled,int nonbuggy,int always,int never,int white,double* out,double* lcb,double* radius) {
 if(n<0||n>362||!input||!values||!out||!lcb||!radius||stdev<=0.)return 1;
 Search search;search.searchParams.lcbStdevs=stdev;search.searchParams.minVisitPropForLCB=minprop;
 search.searchParams.useLcbForSelection=enabled!=0;search.searchParams.useNonBuggyLcb=nonbuggy!=0;
 SearchNode parent;parent.nextPla=white?P_WHITE:0;
 std::unique_ptr<SearchNode[]> nodes(new SearchNode[n]);
 std::vector<SearchChildPointer> children;children.reserve(n);
 for(int i=0;i<n;i++) {
  const KTStats& v=input[i];auto& s=nodes[i].stats;
  s.visits.store(v.visits);s.weightSum.store(v.weightSum);s.weightSqSum.store(v.weightSqSum);
  s.utilityAvg.store(v.utilityAvg);s.utilitySqAvg.store(v.utilitySqAvg);
  s.scoreMeanAvg.store(v.scoreMeanAvg);s.scoreMeanSqAvg.store(v.scoreMeanSqAvg);
  children.push_back({&nodes[i],v.edgeVisits,i});out[i]=values[i];lcb[i]=0.;radius[i]=0.;
 }
 search.post(parent,children,out,nonbest,always!=0,never!=0,lcb,radius);return 0;
}
}
