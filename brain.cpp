// Puyo search core. Bitboards: 16 bits per column, row 0 = bottom.
// 1. Tries EVERY placement of the 3 pieces you can see.
// 2. Plays the best first moves forward with random future pieces.
// Two styles: BUILD (grow a chain, fire at `target`) and DEFEND (get low).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_set>
#include <vector>
typedef unsigned __int128 u128;
struct Board { u128 c[6] = {0,0,0,0,0,0};
  u128 occ() const { return c[0]|c[1]|c[2]|c[3]|c[4]|c[5]; } };
static u128 VIS, COL[6];
static int bits(u128 v){ return __builtin_popcountll((uint64_t)v)+__builtin_popcountll((uint64_t)(v>>64)); }
static int height(u128 o,int x){ unsigned v=(unsigned)(o>>(16*x))&0xFFFF; return v?32-__builtin_clz(v):0; }
static u128 nb(u128 m){ return (m<<1)|(m>>1)|(m<<16)|(m>>16); }
static u128 poppers(u128 m){
  u128 u=m&(m>>1),d=m&(m<<1),l=m&(m>>16),r=m&(m<<16);
  u128 g=((u&d)&(l|r))|((l&r)&(u|d)), two=(u&d)|(l&r)|((u|d)&(l|r));
  g|=two&nb(two);
  if(g) for(;;){ u128 n=(g|nb(g))&m; if(n==g) break; g=n; }
  return g;
}
static int resolve(Board&b){
  for(int chain=0;;chain++){
    u128 gone=0; for(int i=0;i<5;i++) gone|=poppers(b.c[i]&VIS);
    if(!gone) return chain;
    gone|=nb(gone)&b.c[5]&VIS;
    for(int x=0;x<6;x++){
      unsigned g=(unsigned)(gone>>(16*x))&0xFFFF;
      while(g){ int y=31-__builtin_clz(g); g^=1u<<y;
        u128 below=((((u128)1)<<(16*x+y))-1)&COL[x], above=COL[x]&~below&~(((u128)1)<<(16*x+y)), keep=~COL[x]|below;
        for(int i=0;i<6;i++) b.c[i]=(b.c[i]&keep)|((b.c[i]&above)>>1); }
    }
  }
}
static bool add(Board&b,int x,int c){ int y=height(b.occ(),x); if(y>=14) return false; b.c[c]|=((u128)1)<<(16*x+y); return true; }
static int place(Board&b,int a,int k,int x,int r){   // chain length, or -1 if illegal
  static const int dx[4]={0,1,0,-1}; int cx=x+dx[r]; u128 o=b.occ();
  for(int i=std::min({2,x,cx});i<=std::max({2,x,cx});i++) if(i!=2&&height(o,i)>=12) return -1;
  if(r==2){ if(!add(b,cx,k)||!add(b,x,a)) return -1; } else if(!add(b,x,a)||!add(b,cx,k)) return -1;
  int n=resolve(b);
  if((b.occ()>>(16*2+11))&1) return -1;
  return n;
}
static const int MAX_CHAIN=7;                 // longer chains earn nothing extra
struct Ctx { int target; bool defend; double waste; };

static double evaluate(const Board&b,const Ctx&k){
  u128 o=b.occ(); int h[6],total=0;
  for(int x=0;x<6;x++){ h[x]=height(o,x); total+=h[x]; }
  double mean=total/6.0, s=0;
  static const int want[6]={1,0,-1,-2,0,1};
  // height limits: the spawn column (3rd) matters most, then its neighbours
  static const int limit[6]={9,8,7,8,9,10}, weight[6]={40,90,170,90,45,35};
  int garbage=bits(b.c[5]);
  double pressure=std::min(1.0,(total+garbage*2)/40.0);
  for(int x=0;x<6;x++){
    s-=(k.defend?10:14)*std::abs(h[x]-mean-want[x]);
    int d=std::max(0,h[x]-limit[x]); s-=(k.defend?2.2:1.2)*weight[x]*d*d;
    if(h[x]>=11) s-=(k.defend?900:450);
  }
  s-= (k.defend?120:70)*std::max(0,h[2]-6);
  s-= (k.defend?80:45)*std::max(0,std::max(h[1],h[3])-8);
  for(int c=0;c<5;c++) s+=(k.defend?30:26)*(bits(b.c[c]&(b.c[c]<<1))+bits(b.c[c]&(b.c[c]<<16)));
  s-=(k.defend?140:75)*garbage;
  if(k.defend) s-=95*total;
  else s-=18*total*pressure;
  // triggers: what could 1-3 puyos of one colour set off?
  double best=0,second=0;
  for(int x=0;x<6;x++){
    bool blocked=false; for(int i=std::min(x,2);i<=std::max(x,2);i++) if(i!=2&&h[i]>=12) blocked=true;
    if(blocked||h[x]>=12) continue;
    for(int c=0;c<5;c++){
      if(!((nb(b.c[c])>>(16*x+h[x]))&1)) continue;
      Board t=b;
      for(int need=1;need<=3;need++){
        if(!add(t,x,c)) break;
        Board u=t; int n=resolve(u);
        if(!n) continue;
        int left=bits(u.occ()); int cleared=total+need-left;
        double v;
        if(k.defend) v=35*cleared+70*n*n-55*need+8*garbage;          // an escape route
        else {
          int m=std::min(n,k.target);
          v=m*m*85+m*140-110*need+h[x]*8-10*left;
          if(n<k.target && (garbage>0 || total>=30)) v += 18*cleared + 25*n*n;
          if(n>=2 && total>=36) v += 12*cleared;
          v -= 25*pressure*need;
        }
        if(v>best){ second=best; best=v; } else if(v>second) second=v;
        break;
      }
    }
  }
  return s+best+0.2*second;
}

struct Node { Board b; double s,reward; int first; };
static uint64_t hashb(const Board&b){ uint64_t h=1469598103934665603ULL;
  for(int i=0;i<6;i++){ h=(h^(uint64_t)b.c[i])*1099511628211ULL; h=(h^(uint64_t)(b.c[i]>>64))*1099511628211ULL; } return h; }

static const int KNOWN=3;
// Place one piece. False = illegal or death. fire>0 = the target chain went off.
static bool step(const Ctx&k,const Node&n,const int*pair,int x,int r,int depth,Node&m,double&fire){
  if((r==1&&x==5)||(r==3&&x==0)) return false;
  m=n; fire=0;
  int ch=place(m.b,pair[0],pair[1],x,r);
  if(ch<0) return false;
  if(n.first<0) m.first=x+8*r;
  if(!ch) return true;
  int cleared=bits(n.b.occ())+2-bits(m.b.occ());
  if(k.defend) m.reward+=(170*cleared+120*ch*ch)*(1-0.07*depth);   // clear now > later
  else if(ch>=k.target){
    int c=std::min(ch,MAX_CHAIN);
    fire=depth<KNOWN ? 100000+c*10000-depth*2500+cleared*25+m.reward     // certain
                     : 6500+c*1300-(depth-KNOWN)*350+m.reward;           // hoped for
  } else {
    double penalty=k.waste*(25*cleared+110*ch*ch);
    int total=bits(n.b.occ());
    if(total>=34 || bits(n.b.c[5])>0) penalty*=0.35;                // emergency clears are fine
    if(ch>=2 && total>=28) m.reward += 40*cleared + 25*ch*ch;
    m.reward-=penalty;
  }
  return true;
}

static double rollout(const Ctx&k,std::vector<Node> beam,const std::vector<int>&f,int depth_max,int width){
  std::vector<Node> next; std::unordered_set<uint64_t> dup; double fired=-50000;
  int local_width=width;
  if(k.defend) local_width=std::max(10,width*3/4);
  for(int depth=KNOWN;depth<depth_max&&!beam.empty();depth++){
    next.clear(); dup.clear();
    for(auto&n:beam) for(int r=0;r<4;r++) for(int x=0;x<6;x++){
      Node m; double fire;
      if(!step(k,n,&f[(depth-KNOWN)*2],x,r,depth,m,fire)) continue;
      if(fire>0){ fired=std::max(fired,fire); continue; }
      if(!dup.insert(hashb(m.b)).second) continue;
      m.s=m.reward+evaluate(m.b,k); next.push_back(m);
    }
    size_t keep=std::min(next.size(),(size_t)local_width);
    std::partial_sort(next.begin(),next.begin()+keep,next.end(),[](const Node&a,const Node&b){return a.s>b.s;});
    next.resize(keep); beam.swap(next);
  }
  double best=fired; for(auto&n:beam) best=std::max(best,n.s);
  return best;                                   // -50000 = every line dies
}

extern "C" int think(const uint16_t*cells,const int*pairs,int target,int defend,int budget_ms,
                     unsigned seed,int width,int depth_max){
  auto end=std::chrono::steady_clock::now()+std::chrono::milliseconds(budget_ms);
  VIS=0; for(int x=0;x<6;x++){ VIS|=((u128)0x0FFF)<<(16*x); COL[x]=((u128)0xFFFF)<<(16*x); }
  Board root; for(int c=0;c<6;c++) for(int x=0;x<6;x++) root.c[c]|=((u128)cells[c*6+x])<<(16*x);
  std::vector<int> colours;
  for(int c=0;c<5;c++){ bool used=root.c[c]!=0; for(int i=0;i<6;i++) used|=pairs[i]==c; if(used) colours.push_back(c); }
  for(int c=0;c<4&&colours.size()<4;c++)
    if(std::find(colours.begin(),colours.end(),c)==colours.end()) colours.push_back(c);
  Ctx k; k.target=std::max(1,std::min(target,MAX_CHAIN)); k.defend=defend;
  int total=bits(root.occ());
  k.waste=std::max(0.15,std::min(1.0,(40-total)/18.0));
  if(defend){ depth_max=std::min(depth_max,7); width=std::max(12,width-2); }
  else if(total>=34) width=std::max(width,18);

  // --- step 1: every placement of the visible pieces ---
  std::vector<Node> level={{root,0,0,-1}},next; std::unordered_set<uint64_t> dup;
  double sure[32],kv[32],now[32];
  std::fill(sure,sure+32,-1e18); std::fill(kv,kv+32,-1e18); std::fill(now,now+32,-1e18);
  for(int depth=0;depth<KNOWN;depth++){
    next.clear(); dup.clear();
    for(auto&n:level) for(int r=0;r<4;r++) for(int x=0;x<6;x++){
      Node m; double fire;
      if(!step(k,n,&pairs[depth*2],x,r,depth,m,fire)) continue;
      if(depth==0) now[m.first]=m.reward+evaluate(m.b,k);
      if(fire>0){ sure[m.first]=std::max(sure[m.first],fire); continue; }
      if(!dup.insert(hashb(m.b)^(m.first+1)*0x9E3779B97F4A7C15ULL).second) continue;
      next.push_back(m);
    }
    level.swap(next);
  }
  int best=-1; double bv=-1e18;
  for(int m=0;m<32;m++) if(sure[m]>bv){ bv=sure[m]; best=m; }
  if(best>=0) return best;                       // the chain we want is certain: take it
  for(auto&n:level){ n.s=n.reward+evaluate(n.b,k); kv[n.first]=std::max(kv[n.first],n.s); }

  // --- step 2: play the best first moves forward with random pieces ---
  std::vector<int> cand; for(int m=0;m<32;m++) if(kv[m]>-1e17) cand.push_back(m);
  if(cand.empty()){                              // doomed within 3 pieces: stall
    best=2; for(int m=0;m<32;m++) if(now[m]>bv){ bv=now[m]; best=m; }
    return best;
  }
  std::sort(cand.begin(),cand.end(),[&](int a,int b){ return kv[a]+0.25*now[a]>kv[b]+0.25*now[b]; });
  if(cand.size()>(size_t)(defend?16:14)) cand.resize(defend?16:14);
  const int C=cand.size(), MAXS=600;
  std::sort(level.begin(),level.end(),[](const Node&a,const Node&b){return a.s>b.s;});
  std::vector<std::vector<Node>> seeds(C);
  for(auto&n:level) for(int i=0;i<C;i++) if(n.first==cand[i]&&seeds[i].size()<14) seeds[i].push_back(n);
  std::vector<double> res((size_t)C*MAXS,0); std::atomic<int> unit{0};
  std::vector<int> done(MAXS,0); std::mutex lock;
  auto work=[&](){
    for(;;){
      int u=unit++, i=u%C, sample=u/C;
      if(sample>=MAXS||(sample>0&&std::chrono::steady_clock::now()>=end)) break;
      std::mt19937 rng(seed+sample*7919);        // same future for every candidate
      std::vector<int> f; for(int j=KNOWN*2;j<depth_max*2;j++) f.push_back(colours[rng()%colours.size()]);
      double v=rollout(k,seeds[i],f,depth_max,width);
      std::lock_guard<std::mutex> g(lock); res[(size_t)sample*C+i]=v; done[sample]++;
    }
  };
  unsigned hw=std::thread::hardware_concurrency(), nt=hw>3?hw-2:2;
  std::vector<std::thread> ts; for(unsigned i=0;i<nt;i++) ts.emplace_back(work); for(auto&t:ts) t.join();
  for(int i=0;i<C;i++){
    double sum=0; int count=0;
    for(int s=0;s<MAXS;s++) if(done[s]==C){ sum+=res[(size_t)s*C+i]; count++; }
    int m=cand[i];
    double v=0.35*kv[m]+0.65*(count?sum/count:kv[m])+0.25*now[m];
    if(v>bv){ bv=v; best=m; }
  }
  return best<0?cand[0]:best;
}
