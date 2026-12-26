// Isolated component ABI. The included bodies are generated from pinned original
// KataGo files; never link these fixture types into the full Search executable.
#include "upstream_tank_stats.hpp"
#include "search/distributiontable.h"
#include "core/fancymath.h"
#include <array>
#include <cmath>
#include <cassert>
#include <thread>
#include <vector>
#include <memory>
using namespace std;
#include "recompute_math.inc"

namespace KTRecompute {
using KataTankStats::NodeStats;
using KataTankStats::NodeStatsAtomic;
using Loc=int;
enum Player {C_EMPTY=0,P_WHITE=1,P_BLACK=2};
Player getOpp(Player p){return p==P_WHITE?P_BLACK:P_WHITE;}
struct Board {static constexpr Loc NULL_LOC=-1;};
namespace NNPos {constexpr int MAX_NN_POLICY_SIZE=362;}
struct SearchNode;
#include "recompute_stats.inc"
struct Params {
 double valueWeightExponent,noisePruneUtilityScale,noisePruningCap,chosenMoveSubtract,chosenMovePrune;
 double winLossUtilityFactor,noResultUtilityForWhite,subtreeValueBiasFactor,subtreeValueBiasWeightExponent;
 double uncertaintyExponent,uncertaintyCoeff,uncertaintyMaxWeight,patternBonus;
 int64_t evalCacheMinVisits,visitCap;
 int useNoisePruning,rootNoiseEnabled,useUncertainty,useEvalCache,useGraphSearch,isRoot,white,supportsShorttermError,forceNonTerminal,enableBias;
};
struct SearchParams: Params {bool antiMirror=false;};
struct Direct {
 float whiteWinProb,whiteLossProb,whiteNoResultProb,whiteScoreMean,whiteScoreMeanSq,whiteLead,shorttermWinlossError,shorttermScoreError;
};
struct NNOutput:Direct {
 vector<float> policy;
 const float* getPolicyProbsMaybeNoised()const{return policy.data();}
};
struct EvalCacheEntry {
 float avgWinLoss,avgNoResult,avgScoreMean,avgLead,cacheWeight;
};
struct SubtreeValueBiasEntry {
 double deltaUtilitySum=0,weightSum=0;
 atomic_flag entryLock=ATOMIC_FLAG_INIT;
};
struct ConstSearchNodeChildrenReference {
 const SearchChildPointer* ptr;
 int count;
 const SearchChildPointer& operator[](int i)const{return ptr[i];}
 int getCapacity()const{return count;}
};
struct SearchNode {
 NodeStatsAtomic stats;
 atomic_flag statsLock=ATOMIC_FLAG_INIT;
 atomic<int32_t> dirtyCounter{0};
 atomic<VisitCapSnapshot*> visitCapSnapshot{nullptr};
 Player nextPla=P_WHITE;
 bool forceNonTerminal=false;
 int patternBonusHash=0;
 shared_ptr<EvalCacheEntry> evalCacheEntry;
 shared_ptr<SubtreeValueBiasEntry> subtreeValueBiasTableEntry;
 double lastSubtreeValueBiasDeltaSum=0,lastSubtreeValueBiasWeight=0;
 NNOutput nn{};
 unique_ptr<SearchChildPointer[]> children;
 int count=0;
 ~SearchNode(){delete visitCapSnapshot.load();}
 ConstSearchNodeChildrenReference getChildren()const{return {children.get(),count};}
 const NNOutput* getNNOutput()const{return &nn;}
};
#include "recompute_stats_impl.inc"
struct SearchThread {vector<MoreNodeStats> statsBuf;explicit SearchThread(int n):statsBuf(n){}};
struct Evaluator {bool supported;bool supportsShorttermError()const{return supported;}};
using Score=double(*)(double,double);
using Derivative=double(*)(double);
struct Search {
 SearchParams searchParams;
 Player mirroringPla=C_EMPTY;
 const SearchNode* rootNode=nullptr;
 DistributionTable* valueWeightDistribution=nullptr;
 static constexpr double VALUE_WEIGHT_DEGREES_OF_FREEDOM=3.0;
 Evaluator evaluator;
 Evaluator* nnEvaluator=&evaluator;
 Score score;
 Derivative derivative;
 Search(const Params& p,Score s,Derivative d):searchParams{p,false},evaluator{p.supportsShorttermError!=0},score(s),derivative(d) {
#include "recompute_distribution.inc"
 }
 ~Search(){delete valueWeightDistribution;}
 int getPos(Loc p)const{return p;}
 int64_t getVisitCap(Player)const{return searchParams.visitCap;}
 double getPatternBonus(int,Player)const{return searchParams.patternBonus;}
 double getResultUtility(double,double)const;
 double getScoreUtility(double a,double b)const{return score(a,b);}
 double getApproxScoreUtilityDerivative(double a)const{return derivative(a);}
 double computeWeightFromNNOutput(const NNOutput*)const;
 void updateStatsAfterPlayout(SearchNode&,SearchThread&,bool);
 void recomputeNodeStats(SearchNode&,SearchThread&,int,bool);
 void adjustEvalsFromCacheHelper(const shared_ptr<EvalCacheEntry>&,int64_t,double&,double&,double&,double&,double&,double*);
 void downweightBadChildrenAndNormalizeWeight(int,double,double,double,double,vector<MoreNodeStats>&)const;
 double pruneNoiseWeight(vector<MoreNodeStats>&,int,double,const double*)const;
};
#include "recompute_body.inc"
}
struct Child {
 int64_t visits,edgeVisits;
 double winLossValueAvg,noResultValueAvg,scoreMeanAvg,scoreMeanSqAvg,leadAvg,utilityAvg,utilitySqAvg,weightSum,weightSqSum,policy;
};
extern "C" int kt_recompute(const KTRecompute::Params* p,const Child* children,int n,const KTRecompute::Direct* direct,const KTRecompute::EvalCacheEntry* cache,KTRecompute::Score score,KTRecompute::Derivative derivative,int updates,int threads,double* out,double* caps) {
 using namespace KTRecompute;
 if(!p||!direct||!score||!derivative||!out||n<0||n>362||updates<1||threads<1||threads>updates||threads>32)return -1;
 if(n>0&&(!children||!caps))return -1;
 try{
  Search s(*p,score,derivative);SearchNode parent;
  parent.nextPla=p->white?P_WHITE:P_BLACK;parent.forceNonTerminal=p->forceNonTerminal!=0;
  parent.children=make_unique<SearchChildPointer[]>(n);parent.count=n;
  static_cast<Direct&>(parent.nn)=*direct;
  if(p->isRoot)s.rootNode=&parent;
  if(cache)parent.evalCacheEntry=make_shared<EvalCacheEntry>(*cache);
  if(p->enableBias)parent.subtreeValueBiasTableEntry=make_shared<SubtreeValueBiasEntry>();
  auto nodes=make_unique<SearchNode[]>(n);
  for(int i=0;i<n;i++){
   const auto& c=children[i];auto& t=nodes[i].stats;
   t.visits.store(c.visits);t.winLossValueAvg.store(c.winLossValueAvg);t.noResultValueAvg.store(c.noResultValueAvg);
   t.scoreMeanAvg.store(c.scoreMeanAvg);t.scoreMeanSqAvg.store(c.scoreMeanSqAvg);t.leadAvg.store(c.leadAvg);
   t.utilityAvg.store(c.utilityAvg);t.utilitySqAvg.store(c.utilitySqAvg);t.weightSum.store(c.weightSum);t.weightSqSum.store(c.weightSqSum);
   parent.children[i].store(&nodes[i]);parent.children[i].setMoveLoc(i);parent.children[i].setEdgeVisits(c.edgeVisits);
   parent.nn.policy.push_back(static_cast<float>(c.policy));
  }
  auto work=[&](int tid){SearchThread t(n);for(int i=tid;i<updates;i+=threads)s.updateStatsAfterPlayout(parent,t,p->isRoot!=0);};
  // Join even if a thread creation throws.
  vector<thread> workers;
  try{for(int i=1;i<threads;i++)workers.emplace_back(work,i);}catch(...){for(auto& t:workers)t.join();return -1;}
  work(0);for(auto& t:workers)t.join();
  const NodeStats v(parent.stats);
  out[0]=v.visits;out[1]=v.winLossValueAvg;out[2]=v.noResultValueAvg;out[3]=v.scoreMeanAvg;
  out[4]=v.scoreMeanSqAvg;out[5]=v.leadAvg;out[6]=v.utilityAvg;out[7]=v.utilitySqAvg;
  out[8]=v.weightSum;out[9]=v.weightSqSum;out[10]=parent.dirtyCounter.load();
  out[11]=parent.lastSubtreeValueBiasDeltaSum;out[12]=parent.lastSubtreeValueBiasWeight;
  auto* snap=parent.visitCapSnapshot.load();out[13]=snap?snap->entries.size():0;
  for(int i=0;i<n;i++)caps[i]=snap?snap->getWeightFrac(i):0;
  return 0;
 }catch(...){return -1;}
}
