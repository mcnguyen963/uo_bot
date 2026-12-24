// Puyo engine. Bitboards: 16 bits per column, row 0 = bottom. Colours 0-4, 5 = garbage.

//  1. attacks(): every chain the 3 visible pieces can fire, with the garbage it sends.

//  2. build():   beam search over many random futures; which first move leads to the biggest chain?

//  3. decide():  fire now or keep building, given incoming garbage and the other boards.

#include <algorithm>

#include <atomic>

#include <chrono>

#include <cmath>

#include <cstdint>

#include <cstring>

#include <mutex>

#include <random>

#include <thread>

#include <unordered_set>

#include <vector>

typedef unsigned __int128 u128;

typedef std::chrono::steady_clock Clock;

struct Board { u128 c[6] = {0,0,0,0,0,0};

  u128 occ() const { return c[0]|c[1]|c[2]|c[3]|c[4]|c[5]; } };


// ---------------------------------------------------------------- rules (Puyo Tsu)

static constexpr u128 ONE=1;

static constexpr u128 columns(unsigned m){ u128 v=0; for(int x=0;x<6;x++) v|=((u128)m)<<(16*x); return v; }

static constexpr u128 VIS=columns(0x0FFF);          // row 13 is hidden: it holds puyos but they never pop

static const int ROWS=13;                           // anything placed above row 13 disappears

static const int POWER[19]={0,8,16,32,64,96,128,160,192,224,256,288,320,352,384,416,448,480,512};

static const int COLOUR_BONUS[6]={0,0,3,6,12,24};

static const int GROUP_BONUS[12]={0,0,0,0,0,2,3,4,5,6,7,10};

static const int POINTS_PER_GARBAGE=70, MAX_DROP=30, ALL_CLEAR=30;   // emptying the board adds 30 to the next attack


static inline int bits(u128 v){ return __builtin_popcountll((uint64_t)v)+__builtin_popcountll((uint64_t)(v>>64)); }

static inline int height(u128 o,int x){ unsigned v=(unsigned)(o>>(16*x))&0xFFFF; return v?32-__builtin_clz(v):0; }

static inline u128 nb(u128 m){ return (m<<1)|(m>>1)|(m<<16)|(m>>16); }

// The same board as eight 16-bit lanes, one per column. Vector code that compiles to SSE on Intel and NEON on a Mac.

typedef uint16_t Lanes __attribute__((vector_size(16)));

static inline Lanes lanes(u128 v){ Lanes r; std::memcpy(&r,&v,16); return r; }

static inline u128 whole(Lanes v){ u128 r; std::memcpy(&r,&v,16); return r; }

static inline bool any(Lanes v){ uint64_t w[2]; std::memcpy(w,&v,16); return w[0]|w[1]; }

static inline Lanes toleft(Lanes v){ return __builtin_shufflevector(v,Lanes{},1,2,3,4,5,6,7,8); }

static inline Lanes toright(Lanes v){ return __builtin_shufflevector(v,Lanes{},8,0,1,2,3,4,5,6); }

static inline Lanes around(Lanes m){ return (m<<1)|(m>>1)|toleft(m)|toright(m); }

static inline Lanes poppers(Lanes m){                  // every cell that belongs to a group of four or more

  Lanes u=m&(m>>1),d=m&(m<<1),l=m&toleft(m),r=m&toright(m);

  Lanes ud=u&d, lr=l&r, uo=u|d, lo=l|r;

  Lanes g=(ud&lo)|(lr&uo), two=ud|lr|(uo&lo);

  g|=two&around(two);

  if(any(g)) for(;;){ Lanes n=(g|around(g))&m; if(!any(n^g)) break; g=n; }

  return g;

}

static inline u128 poppers(u128 m){ return whole(poppers(lanes(m))); }

static inline u128 lowest(u128 v){ return v&(~v+1); }

// Gravity for all columns at once: a parallel "compress" (Hacker's Delight 7-4) on 16-bit lanes.

struct Squeeze { Lanes keep,mv[4];

  explicit Squeeze(Lanes gone){

    keep=~gone; Lanes m=keep,mk=gone<<1;

    for(int i=0;i<4;i++){ Lanes p=mk^(mk<<1); p^=p<<2; p^=p<<4; p^=p<<8;

      mv[i]=p&m; m=(m^mv[i])|(mv[i]>>(1<<i)); mk&=~p; } }

  Lanes operator()(Lanes v) const { v&=keep; for(int i=0;i<4;i++){ Lanes t=v&mv[i]; v=(v^t)|(t>>(1<<i)); } return v; } };

static int resolve(Board&b,int*score=nullptr){

  Lanes c[6]; for(int i=0;i<6;i++) c[i]=lanes(b.c[i]);

  int id[5],in=0; for(int i=0;i<5;i++) if(b.c[i]) id[in++]=i;   // only the colours in play

  const bool junk=b.c[5]!=0; const Lanes vis=lanes(VIS);

  int chain=0;

  for(;;chain++){

    Lanes gone{}; int colours=0,group=0,n=0;

    for(int j=0;j<in;j++){ int i=id[j];

      Lanes q=poppers(c[i]&vis); if(!any(q)) continue;

      gone|=q;

      if(score){ u128 p=whole(q); colours++; int k=bits(p); n+=k;

        if(k<8) group+=GROUP_BONUS[k];                  // fewer than 8 cells can only be one group

        else while(p){ u128 g=lowest(p); for(;;){ u128 t=(g|nb(g))&p; if(t==g) break; g=t; } p&=~g; group+=GROUP_BONUS[std::min(bits(g),11)]; } }

    }

    if(!any(gone)) break;

    if(score) *score+=10*n*std::max(1,std::min(999,POWER[std::min(chain,18)]+COLOUR_BONUS[colours]+group));

    if(junk) gone|=around(gone)&c[5]&vis;

    Squeeze fall(gone); for(int j=0;j<in;j++) c[id[j]]=fall(c[id[j]]);

    if(junk) c[5]=fall(c[5]);

  }

  if(chain) for(int i=0;i<6;i++) b.c[i]=whole(c[i]);

  return chain;

}

static inline void add(Board&b,int x,int c){ int y=height(b.occ(),x); if(y<ROWS) b.c[c]|=ONE<<(16*x+y); }

static inline bool dead(const Board&b){ return (b.occ()>>(16*2+11))&1; }

static const int DX[4]={0,1,0,-1};

enum { P_CHAIN,P_NEED,P_HIGH,P_SECOND,P_LINK,P_TRIPLE,P_SHAPE,P_DANGER,P_GARBAGE,P_FIRE,P_SAT,P_HARASS,P_KEEP,P_MARGIN,P_LEAF,P_WASTE,P_FULL,P_ANSWER,P_PUNISH,P_HOLD,P_WAIT,P_FULLWAIT,P_BURIED,P_LATE,P_SHARED,P_FORM,P_TEAR,P_SPEED,P_STEP,

  P_CHI,P_WELL,P_BUMP,P_PAIR,P_L3,P_LOOP,P_W0,P_W1,P_W2,P_W3,P_W4,P_W5,

  P_PLAY,P_TRUST,P_EDGE,P_ROWCOST,P_SOFT,P_FOE,P_BURY,P_NOISE,P_BURN,P_FORKS,P_FORKWIDTH,P_DELAY,P_ROUNDS,P_EDGE2,P_NONE,P_FADE,P_CLIMB,P_LATER,P_JUDGE,P_EXPLORE,P_DELAY2,P_EDGE3,P_OVER,P_COUNT };

static double P[P_COUNT]={ 300,65.53,39.69,0,0,3.113,21.27,60,100,0.90,1e9,5,0.85,1.0,0.6,75.48,74,1.15,36,60,2,76,54,0.2,0,0,0,0.01,1.8,

  52.02,29.35,35.5,63.64,118.1,1,0.6038,1.427,1.506,-2.001,-1.173,-0.5456,1,0.9,0.02,0.35,0.5,1.0,60,0.2,1,3,14,0.02,3,0.08,0.3,0,1,0,1,0,0.005,-0.01,1 };

// Can a piece get to every column from the spawn out to x? A full (12 high) column can be crossed only after a

// floor kick: rotating on top of an 11-high column, or a quick turn when both neighbours of the spawn are full.

static bool crossing(const int*h,int x,bool climb){

  int d=x<2?-1:1;

  for(int i=2+d;i!=x+d&&x!=2;i+=d) if(h[i]>=12){

    if(!climb) return false;

    for(int k=i;k!=x+d;k+=d) if(h[k]>12) return false;

    if(h[1]>=12&&h[3]>=12) return true;

    for(int k=i-d;k>=0&&k<6&&h[k]<12;k-=d) if(h[k]==11) return true;

    return false; }

  return true;

}

static const u128 FULL12=columns(0x0800);

static bool reachable(u128 o,int x,int r,bool climb){

  int cx=x+DX[r]; if(cx<0||cx>5) return false;

  if(!(o&FULL12)) return true;                         // nothing is full: every placement is open

  int h[6]; for(int i=0;i<6;i++) h[i]=height(o,i);

  if(h[x]+(r==2)>12||h[cx]+(r==0)>12) return false;    // nothing may be left above row 13

  int far=std::abs(cx-2)>std::abs(x-2)?cx:x;

  return crossing(h,far,climb);

}

static int place(Board&b,int a,int k,int x,int r,int*score=nullptr,bool climb=false){   // chain length, or -1 if illegal/dead

  if(!reachable(b.occ(),x,r,climb||P[P_OVER]>0)) return -1;

  int cx=x+DX[r];

  if(r==2){ add(b,cx,k); add(b,x,a); } else { add(b,x,a); add(b,cx,k); }

  int n=resolve(b,score);

  return dead(b)?-1:n;

}

static int drop_garbage(Board&b,int n,unsigned seed){                  // returns what is still waiting

  int d=std::min(n,MAX_DROP);

  for(int i=0;i<d/6;i++) for(int x=0;x<6;x++) add(b,x,5);

  int order[6]={0,1,2,3,4,5};

  for(int i=0;i<d%6;i++){ seed=seed*1103515245u+12345u; int j=i+(seed>>16)%(6-i); std::swap(order[i],order[j]); add(b,order[i],5); }

  return n-d;

}


// ---------------------------------------------------------------- evaluation

struct Pot { int chain=0,score=0,need=0; double v=0,second=0; };


// What could 1..most puyos of one colour, dropped in one column, set off?

// room to stretch the chain around its trigger: neighbouring columns that are no higher

static int stretch(const int*h,int x){

  int n=0;

  for(int d=-1;d<=1;d+=2){ for(int i=x+d;i>=0&&i<6&&h[i]<=h[x];i+=d) n++; for(int i=x+d;i>=0&&i<6&&h[i]<h[x];i+=d) n++; }

  return n;

}

static Pot potential(const Board&b,int most,bool want_score){

  Pot p; u128 o=b.occ(); int h[6]; for(int x=0;x<6;x++) h[x]=height(o,x);

  bool open[6]; const bool tall=o&FULL12;

  for(int x=0;x<6;x++) open[x]=x==2?h[2]<11:h[x]<12&&(!tall||crossing(h,x,P[P_OVER]>0));

  for(int x=0;x<6;x++){

    if(!open[x]) continue;

    for(int c=0;c<5;c++){

      if(!((nb(b.c[c])>>(16*x+h[x]))&1)) continue;

      u128 m=b.c[c];

      for(int need=1;need<=most&&h[x]+need<=12;need++){

        m|=ONE<<(16*x+h[x]+need-1);

        if(!poppers(m&VIS)) continue;

        Board t=b; t.c[c]=m; int s=0,n=resolve(t,want_score?&s:nullptr);

        double v=n*P[P_CHAIN]-need*P[P_NEED]+h[x]*P[P_HIGH]+(P[P_CHI]!=0?P[P_CHI]*stretch(h,x):0);

        if(v>p.v){ p.second=p.v; p.v=v; p.chain=n; p.need=need; } else if(v>p.second) p.second=v;

        if(s>p.score) p.score=s;

        break;

      }

    }

  }

  return p;

}

// GTR opening: A folds the chain back over B. Counts matching cells; any clash scores nothing.

static int gtr(const Board&b,bool mirror){

  static const int cell[6][3]={{0,1,0},{0,2,0},{1,1,0},{0,0,1},{1,0,1},{2,1,1}};    // x, y, A or B

  int col[2]={-1,-1},n[2]={0,0};

  for(auto&t:cell){ int x=mirror?5-t[0]:t[0]; u128 m=ONE<<(16*x+t[1]); 

    for(int c=0;c<6;c++) if(b.c[c]&m){ if(c==5||(col[t[2]]>=0&&col[t[2]]!=c)) return 0; col[t[2]]=c; n[t[2]]++; } }

  if(col[0]>=0&&col[0]==col[1]) return 0;

  return n[0]*n[0]+n[1]*n[1];                         // 0..18: complete groups count most

}

static double evaluate(const Board&b){

  u128 o=b.occ(); int h[6],total=0; for(int x=0;x<6;x++){ h[x]=height(o,x); total+=h[x]; }

  double mean=total/6.0,s=0,danger=P[P_DANGER]*(b.c[5]?2:1);     // buried boards must stay low

  for(int x=0;x<6;x++){ s-=P[P_SHAPE]*std::fabs(h[x]-mean-P[P_W0+x]); int d=h[x]-(x==2?9:11); if(d>0) s-=danger*d*d*(x==2?3:1); }

  for(int c=0;c<5;c++){ u128 m=b.c[c]&VIS; if(!m) continue;

    u128 v=m&(m<<1), w=m&(m<<16), u=m&(m>>1), l=m&(m>>16);

    s+=P[P_LINK]*(bits(v)+bits(w))+P[P_TRIPLE]*(bits(v&u)+bits(w&l)+bits((v|u)&(w|l))); }

  if(P[P_WELL]!=0||P[P_BUMP]!=0) for(int x=0;x<6;x++){

    int l=x?h[x-1]:99,rr=x<5?h[x+1]:99,lo=std::min(l,rr); if(lo>h[x]) s-=P[P_WELL]*(lo-h[x]);

    if(x&&x<5&&h[x]>std::max(l,rr)) s-=P[P_BUMP]*(h[x]-std::max(l,rr)); }

  if(P[P_PAIR]!=0||P[P_L3]!=0) for(int c=0;c<5;c++){ u128 m=b.c[c]&VIS; if(!m) continue;   // lone pairs, and cells that make a three

    u128 u=m&(m>>1),d=m&(m<<1),l=m&(m<<16),e=m&(m>>16), three=((u|d)&(l|e))|(u&d)|(l&e);

    s+=P[P_L3]*bits(three)+P[P_PAIR]*bits((u|l)&~(three|nb(three))); }

  s-=P[P_GARBAGE]*bits(b.c[5]);

  Pot p=potential(b,3,false);

  if(P[P_FORM]>0) s+=P[P_FORM]*std::max(gtr(b,false),gtr(b,true));

  return s+p.v+P[P_SECOND]*p.second;

}


// ---------------------------------------------------------------- search

static const int KNOWN=3;

struct Node { Board b; double s; int first,pending; double bias=0,t=0; };   // t = time used, in placements

struct Attack { int first=-1,depth=0,chain=0,garbage=0,pending=0; Pot after; Board b; };

struct Query {

  Board me; int pairs[6],ahead[6]; int incoming,turns;   // garbage on its way, and pieces I can place before it lands

                                                     // ahead: my pieces 4-6 if the opponent already showed them, else -1

  int width,depth,samples,threads; Clock::time_point end; unsigned seed;

};

static uint64_t hashb(const Board&b){ uint64_t h=1469598103934665603ULL;

  for(int i=0;i<6;i++){ h=(h^(uint64_t)b.c[i])*0x9E3779B97F4A7C15ULL; h^=h>>29; h=(h^(uint64_t)(b.c[i]>>64))*0xBF58476D1CE4E5B9ULL; h^=h>>32; } return h; }


// Place a piece, cancel garbage with the chain, let what is left land.

static bool step(const Query&q,const Node&n,const int*pair,int x,int r,int depth,Node&m,int&chain,int&garbage){

  m=n; int score=0; chain=place(m.b,pair[0],pair[1],x,r,&score); if(chain<0) return false;

  garbage=score/POINTS_PER_GARBAGE;

  if(P[P_TEAR]>0&&(r==1||r==3)){ u128 o=n.b.occ(); m.bias-=P[P_TEAR]*std::abs(height(o,x)-height(o,x+DX[r])); }

  if(n.first<0) m.first=x+8*r;

  m.t=n.t+1+chain*P[P_STEP];

  if(m.pending){                                       // what a chain does not cancel still falls (Tsu)

    m.pending=std::max(0,m.pending-garbage);

    if(m.pending&&m.t-1>=q.turns){ m.pending=drop_garbage(m.b,m.pending,q.seed+depth); if(dead(m.b)) return false; }

  }

  return true;

}

static double worth(int garbage){ return std::min((double)garbage,P[P_SAT]); }


struct Build { double v[32]; double expect=0; int samples=0; bool alive[32]; };

// One random future: best chain each first move can reach.

static void future(const Query&q,const std::vector<Node>&start,const int*known,int from,int unit,unsigned seed,double*out){

  std::mt19937 rng(seed); int f[2*24]; 

  bool used[5]={0}; int cols[5],nc=0;

  for(int c=0;c<5;c++){ used[c]=q.me.c[c]!=0; for(int i=0;i<6;i++) used[c]|=q.pairs[i]==c; if(used[c]) cols[nc++]=c; }

  for(int c=0;c<4&&nc<4;c++) if(!used[c]) cols[nc++]=c;

  for(int i=0;i<q.depth*2;i++){ int r=cols[rng()%nc]; f[i]=i<KNOWN*2?known[i]:i<KNOWN*2+6&&q.ahead[i-KNOWN*2]>=0?q.ahead[i-KNOWN*2]:r; }

  if(P[P_LOOP]>0&&unit<6&&nc==4){                      // six fixed futures that hold every mixed pair equally often

    static const int loop[6][4]={{0,1,2,3},{0,2,1,3},{0,3,1,2},{1,2,0,3},{1,3,0,2},{2,3,0,1}};

    for(int i=from*2;i<q.depth*2;i++) if(i>=KNOWN*2+6||q.ahead[i-KNOWN*2]<0) f[i]=cols[loop[unit][(i-from*2)%4]]; }

  std::vector<Node> beam=start,next; std::unordered_set<uint64_t> dup;

  for(int d=from;d<q.depth&&!beam.empty();d++){

    next.clear(); dup.clear();

    bool same=f[d*2]==f[d*2+1];

    for(auto&n:beam) for(int r=0;r<(same?2:4);r++) for(int x=0;x<6;x++){

      Node m; int ch,g; if(!step(q,n,&f[d*2],x,r,d,m,ch,g)) continue;

      if(ch){ out[m.first]=std::max(out[m.first],worth(g)*std::max(0.05,1-P[P_SPEED]*d)*(q.incoming&&d>q.turns?P[P_LATE]:1)); if(ch>2&&!m.pending) continue; }

      if(!dup.insert(hashb(m.b)).second) continue;

      m.s=evaluate(m.b)+m.bias-P[P_WASTE]*(ch>0); next.push_back(m);

    }

    size_t keep=std::min(next.size(),(size_t)q.width);

    std::nth_element(next.begin(),next.begin()+keep,next.end(),[](const Node&a,const Node&b){return a.s>b.s;});

    next.resize(keep); beam.swap(next);

  }

  for(auto&n:beam){ out[n.first]=std::max(out[n.first],0.01);

    Pot p=potential(n.b,3,true); out[n.first]=std::max(out[n.first],P[P_LEAF]*(q.incoming?P[P_LATE]:1)*worth(p.score/POINTS_PER_GARBAGE)); }

}

static Build build(const Query&q,const std::vector<Node>&level){

  Build r; std::fill(r.v,r.v+32,0.0); std::fill(r.alive,r.alive+32,false);

  for(auto&n:level) r.alive[n.first]=true;

  std::vector<Node> start=level; size_t keep=std::min(start.size(),(size_t)q.width*2);

  std::partial_sort(start.begin(),start.begin()+keep,start.end(),[](const Node&a,const Node&b){return a.s>b.s;});

  start.resize(keep);

  std::vector<std::vector<double>> res(q.samples); std::atomic<int> unit{0};

  auto work=[&](){ for(;;){ int u=unit++; if(u>=q.samples||(u>0&&Clock::now()>=q.end)) break;

      std::vector<double> out(32,0.0); future(q,start,q.pairs,KNOWN,u,q.seed+u*7919u,out.data()); res[u]=out; } };

  if(q.threads<=1) work(); else { std::vector<std::thread> ts; for(int i=0;i<q.threads;i++) ts.emplace_back(work); for(auto&t:ts) t.join(); }

  for(auto&o:res) if(!o.empty()){ r.samples++; double top=0; for(int m=0;m<32;m++){ r.v[m]+=o[m]; top=std::max(top,o[m]); } r.expect+=top; }

  if(r.samples){ for(double&v:r.v) v/=r.samples; r.expect/=r.samples; }

  return r;

}


// ---------------------------------------------------------------- decision

// Best garbage this board could send if it gets 1..MAXT more pieces (their pieces are guessed).

static const int MAXT=16, GUESSES=4, FOE_WIDTH=14;

// known: their next three pieces, -1 where they cannot be seen.

static void answers(const Board&b,const int*known,unsigned seed,int threads,double*out){

  double res[GUESSES][MAXT+1]; std::atomic<int> unit{0};

  int cols[5],nc=0; for(int c=0;c<5;c++) if(b.c[c]) cols[nc++]=c;

  for(int c=0;c<5&&nc<4;c++) if(!b.c[c]) cols[nc++]=c;

  auto work=[&](){ for(;;){ int u=unit++; if(u>=GUESSES) break; double*o=res[u]; std::fill(o,o+MAXT+1,0.0);

    std::mt19937 rng(seed+u*104729u); std::vector<Node> beam={{b,0,0,0}},next; std::unordered_set<uint64_t> dup;

    for(int d=1;d<=MAXT&&!beam.empty();d++){

      int p=cols[rng()%nc],k=cols[rng()%nc]; if(d<=3&&known[2*d-2]>=0){ p=known[2*d-2]; k=known[2*d-1]; } o[d]=o[d-1]; next.clear(); dup.clear();

      for(auto&n:beam) for(int t=0;t<(p==k?2:4);t++) for(int x=0;x<6;x++){

        Node m=n; int sc=0,ch=place(m.b,p,k,x,t,&sc); if(ch<0) continue;

        if(ch) o[d]=std::max(o[d],(double)(sc/POINTS_PER_GARBAGE));

        if(ch>2||!dup.insert(hashb(m.b)).second) continue;

        m.s=evaluate(m.b); next.push_back(m); }

      size_t keep=std::min(next.size(),(size_t)FOE_WIDTH);

      std::nth_element(next.begin(),next.begin()+keep,next.end(),[](const Node&a,const Node&b){return a.s>b.s;});

      next.resize(keep); beam.swap(next); } } };

  if(threads<=1) work(); else { std::vector<std::thread> ts; for(int i=0;i<std::min(threads,GUESSES);i++) ts.emplace_back(work); for(auto&t:ts) t.join(); }

  for(int d=0;d<=MAXT;d++){ out[d]=0; for(int u=0;u<GUESSES;u++) out[d]+=res[u][d]/GUESSES; }

}

// ---------------------------------------------------------------- playing it out

// Both boards become curves: the biggest attack (and its chain length) each side can have after 1..SPAN more pieces.

// Everything is timed in placements. A chain of c links lasts c*P_STEP, and the other side keeps placing meanwhile.

static const int SPAN=30;

struct Curve { double g[SPAN+1],c[SPAN+1];

  double at(double t) const { return g[std::max(0,std::min(SPAN,(int)std::floor(t+1e-6)))]; }

  double len(double t) const { return c[std::max(0,std::min(SPAN,(int)std::floor(t+1e-6)))]; } };

static void grow(const Board&b,const int*known,int upto,int width,unsigned seed,Curve&o,bool climb=false){

  std::fill(o.g,o.g+SPAN+1,0.0); std::fill(o.c,o.c+SPAN+1,0.0);

  int cols[5],nc=0; for(int c=0;c<5;c++) if(b.c[c]) cols[nc++]=c;

  for(int c=0;c<5&&nc<4;c++) if(!b.c[c]) cols[nc++]=c;

  std::mt19937 rng(seed); std::vector<Node> beam={{b,0,0,0}},next; std::unordered_set<uint64_t> dup;

  for(int d=1;d<=SPAN;d++){

    o.g[d]=o.g[d-1]; o.c[d]=o.c[d-1]; if(d>upto||beam.empty()) continue;

    int p=cols[rng()%nc],k=cols[rng()%nc]; if(known&&d<=6&&known[2*d-2]>=0){ p=known[2*d-2]; k=known[2*d-1]; }

    next.clear(); dup.clear();

    for(auto&n:beam) for(int t=0;t<(p==k?2:4);t++) for(int x=0;x<6;x++){

      Node m=n; int sc=0,ch=place(m.b,p,k,x,t,&sc,climb); if(ch<0) continue;

      if(ch&&sc/POINTS_PER_GARBAGE>o.g[d]){ o.g[d]=sc/POINTS_PER_GARBAGE; o.c[d]=ch; }

      if(ch>2||!dup.insert(hashb(m.b)).second) continue;

      m.s=evaluate(m.b); next.push_back(m); }

    size_t keep=std::min(next.size(),(size_t)width);

    std::nth_element(next.begin(),next.begin()+keep,next.end(),[](const Node&a,const Node&b){return a.s>b.s;});

    next.resize(keep); beam.swap(next); } }

static Curve mix(const Curve*v,int n){ Curve r; for(int d=0;d<=SPAN;d++){ r.g[d]=r.c[d]=0; for(int i=0;i<n;i++){ r.g[d]+=v[i].g[d]/n; r.c[d]+=v[i].c[d]/n; } } return r; }

template<class F> static void spread(int jobs,int threads,F f){

  if(threads<=1||jobs<=1){ for(int i=0;i<jobs;i++) f(i); return; }

  std::atomic<int> u{0}; std::vector<std::thread> ts;

  for(int t=0;t<std::min(threads,jobs);t++) ts.emplace_back([&]{ for(int i;(i=u++)<jobs;) f(i); });

  for(auto&t:ts) t.join(); }


struct Duel {                                          // all values: my chance to win

  Curve fresh; double myroom=60,foeroom=60;

  static double hit(double n,double space){            // chance that n garbage wins the game for whoever sent it

    if(n<=0) return 0.5; return 0.5+0.46*std::min(1.0,n/std::max(6.0,std::min(space,P[P_BURY]))); }

  static double odds(double a,double b){ return 1/(1+std::exp(-1.7*(a-b)/(P[P_NOISE]*std::max(a,b)+8))); }   // both are only forecasts

  static double gap(double a,double b){ return std::max(0.0,a-b)+0.5*(P[P_NOISE]*std::max(a,b)+8); }

  // One side sends g, the other answers with the best of k pieces. What is left over goes back, and the first side has

  // had that whole chain to rebuild, and so on. An equal trade is therefore good for whoever fired first.

  // left: what the sender can still build. two: what the other side can build. Returns the sender's chance.

  double clash(double g,double k,const Curve&left,const Curve&two,double space,double ownspace,int round=0) const {

    double a=two.at(k); if(a<1) return hit(g,space);

    double win=odds(g,a),back=gap(a,g),lost;

    if(P[P_ROUNDS]<1){ double again=left.at(two.len(k)*P[P_STEP]),hold=odds(again,back); lost=hold*0.6+(1-hold)*(1-hit(gap(back,again),ownspace)); }

    else lost=round>=P[P_ROUNDS]?1-hit(back,ownspace):1-clash(back,two.len(k)*P[P_STEP],fresh,left,ownspace,space,round+1);

    return win*hit(gap(g,a),space)+(1-win)*lost; }

  double sent(double net,double k,const Curve&left,const Curve&two,double lead,double space,double ownspace,const Curve*hurt) const {

    double v=clash(net,k,left,two,space,ownspace);           // hurt: how they grow with this garbage on their board

    return hurt?std::min(v,race(left,*hurt,lead)):net<18?std::min(v,race(left,two,lead-net*P[P_ROWCOST])):v; }                  // small hits can simply be taken

  // Nobody has fired: each side may fire at any time. lead = pieces the other side is ahead (negative: behind).

  double race(const Curve&a,const Curve&b,double lead,int from=1) const {

    double v=0.5; const int H=14;

    for(int s=H;s>=from;s--){

      double ka=s+a.len(s)*P[P_STEP]+lead,kb=s+b.len(s+lead)*P[P_STEP];

      double fa=strike(a.at(s),b,ka,foeroom,myroom),fb=1-strike(b.at(s+lead),a,kb,myroom,foeroom);

      if(s==H) v=0.5*(fa+fb); else { v=0.5+(v-0.5)*(1-P[P_FADE]);                // no lead lasts: they rebuild, I may miss

        v=P[P_SOFT]*std::min(fb,std::max(fa,v))+(1-P[P_SOFT])*std::max(fa,v); } }

    return from>1?0.5+(v-0.5)*(1-P[P_FADE]):v; }

  double strike(double g,const Curve&two,double k,double space,double ownspace) const { return g<1?P[P_NONE]:clash(g,k,fresh,two,space,ownspace); }

};

// ---------------------------------------------------------------- the learned judge

// A small network, trained on this bot's own games, that turns both sides' situation into a chance to win.

// It is antisymmetric: swapping the two players turns p into 1-p.

struct Side { Curve c; double in=0,at=0,busy=0,room=72,cells=0,junk=0; };   // garbage coming, when it lands, when I can move again

static const int FEATS=17,HID1=32,HID2=16,NETSIZE=2*FEATS*HID1+HID1+HID1*HID2+HID2+HID2;

static float NET[NETSIZE]={

.04555,.1369,.009467,-.02996,.05745,.1819,.1061,-.1007,-.04142,.06808,-.132,.08641,.08694,-.1849,-.06647,.1097,.04573,.1003,-.06291,-.1066,.1359,

.1668,-.04103,.1041,.1955,.06683,.1499,.03691,-.07608,-.03698,.05247,.197,-.2086,-.002302,.0787,.05107,-.05579,.2188,.1889,.1996,.07504,-.02719,.1112,

-.05202,.01582,.07599,.2257,.2231,.01787,-.0931,.2129,.03206,-.03619,.1062,.2031,.03039,.1857,-.04296,-.05537,.01197,-.05134,-.3393,.08104,.1468,

.4196,-.01538,.02854,.0974,.09741,.1895,-.1659,.00881,.08263,.08362,.1372,.363,.04743,-.1775,.09095,-.1133,-.1862,.2466,.1491,-.2047,.05816,.009063,

-.01804,.01032,.0717,-.03636,.1798,.1103,-.1217,.05917,-.1075,-.2547,.1879,.2541,-.1805,-.07155,.2044,.1266,-.03249,.07454,.03849,.05219,.1307,.1175,

.0357,-.2121,-.02808,.1294,-.3227,.09737,.2092,-.4707,-.07653,-.04724,.08116,-.04553,-.02051,.05058,.1452,.1909,-.0269,.06614,-.4082,-.3741,-.04898,

-.4196,.06156,-.454,.02154,-.06672,.2643,.03818,.05371,.04633,.1789,.1911,.2653,.252,.245,-.2428,-.1627,-.08225,-.009358,.1122,.1629,-.1603,-.1951,

-.02574,-.04174,.09999,.1465,-.1814,.1894,-.07072,-.04631,-.04461,.1998,.0254,-.1474,-.0008149,.01852,.02673,.06074,.1162,-.2671,.05212,.1414,-.02843,

.09829,.1223,-.08965,.1197,-.009594,.1297,.1841,-.1397,.1618,-.02448,.1588,.1693,.1249,-.0642,.01327,.02608,-.06898,.223,.2215,.2209,.04318,.09782,

-.3311,-.1135,-.07578,-.009335,.0422,.0588,-.06552,.06761,.003299,-.1339,-.07917,.09914,.02493,.1709,.1339,.132,.04714,-.2328,.01983,-.000831,-.08511,

.1501,.08562,-.1106,.06897,-.04862,-.01887,.134,.08869,-.02959,-.03157,.1626,-.05201,-.0541,.2051,.04087,-.007641,.2192,.05095,.1619,.2252,-.04209,

-.03664,-.02699,-.04714,.04004,.1465,.154,.01182,.09069,.129,-.3338,.1631,-.05809,-.1112,.05839,.1389,-.006126,.1167,.002122,-.0586,-.02097,-.06833,

.05652,-.002053,-.07947,-.1213,.1022,.2959,.131,.004863,.05495,-.03538,.02378,.2489,.07229,-.1391,-.03557,-.1625,.00972,-.1125,-.1642,.1133,-.1272,

-.04187,.0212,-.01867,-.1295,-.1539,.09908,-.006254,.09829,-.06374,.07049,-.06085,-.03452,-.1254,.02306,.01948,-.03372,-.06593,-.1271,.09839,-.127,

.05373,-.07903,-.1065,-.001584,-.09456,.02535,.01994,-.1279,.03136,.1098,.0242,.05157,-.07489,-.01008,.05197,.2045,.1301,.09663,.01488,.001219,.0836,

.1538,.05085,-.07694,-.0575,.05304,.1286,.2496,.1586,.113,.2168,-.009485,-.3487,-.1199,.2112,.004324,.05542,.2368,.03705,.1756,.2209,.1789,.01048,

-.01933,.2536,.168,.007136,.2893,.1591,-.1137,-.09383,.06137,-.1817,.2459,.1478,.03116,.006841,.1737,-.02609,.08925,-.05743,-.01663,-.04651,-.1167,

-.1444,.1191,.3194,.1971,.1209,-.0144,-.1129,-.01433,.005408,.1575,-.2298,-.01957,-.02741,.01019,.1818,.2421,.2367,.2464,.231,.0863,.1555,.2075,.155,

.3031,.1887,.2323,-.005334,-.005427,.1363,-.01599,-.06797,-.00302,-.05191,.21,.251,.06036,-.1092,.2237,.01082,-.3499,.09011,.2744,.3569,-.1017,.03068,

.2035,-.2306,-.01527,-.1186,-.02184,.2008,.09279,-.09947,-.134,-.01597,-.2574,.251,.1819,-.2127,.3056,-.0918,-.0113,.2327,-.148,-.2156,-.1933,-.1138,

-.04659,-.1717,-.1047,.02294,-.09166,-.2315,-.2964,.2201,-.03774,-.003793,-.2543,-.05539,-.2745,.03048,.1481,-.02733,.2057,.0199,.1712,.08129,-.3582,

.1291,.143,.03953,.2189,.04151,.05087,.01362,.1624,-.09883,-.06305,-.1674,-.1484,.05936,-.1181,.009457,.0511,.2925,-.03473,-.1256,.06552,.02136,.1788,

.2063,.02714,-.05852,-.07911,-.09412,.1472,-.07101,.2268,.0136,.009623,-.0637,.3144,.06216,.1275,.2292,.1693,.07906,.08348,.03435,-.08904,.1527,

-.04562,.1903,.1107,-.03672,.02927,.2975,.2231,-.3337,.1496,.1639,.0393,.288,.1085,.02287,.1051,.02659,.08893,-.01474,.1539,-.06252,.03468,.1152,

.09793,-.0486,.2239,.1491,-.0236,.1998,.01416,.09941,.02109,-.03632,-.1984,.2019,.01441,.06157,.06249,.2551,.2704,.0378,-.03512,-.3354,-.008107,

.00103,-.1728,.0849,.1846,-.1639,.0262,.08079,-.07529,.06389,.1847,.04143,.1025,.063,.3152,-.05103,-.376,.1495,-.0431,-.01714,.1375,.1678,-.1173,

.07788,.09834,-.1408,-.06205,-.005885,.04926,-.01033,.21,-.01889,-.01308,.3751,.1445,.1231,.2608,-.0188,-.0719,.1195,.1774,-.1748,-.08018,.1022,.2001,

.09425,-.03713,-.01635,.2048,.08691,-.3002,.02297,.1,.06783,.28,.1378,-.2244,-.1832,.2375,.05434,.06136,-.121,.06607,.2043,.191,-.09478,-.1012,.1375,

.2127,-.07104,.05852,.05526,-.04777,.05201,.04076,-.1179,-.04922,.1513,-.04896,.1733,.2106,.1891,.1761,.2114,-.1858,-.06672,.2028,.002862,.008071,

.1559,-.1969,.1128,.06351,-.1184,.02467,.1671,.04544,.183,.121,.1198,.003892,.1894,-.08129,-.1008,.2102,-.06014,.04598,.1756,.08693,-.2148,.2296,

-.00376,.291,.01231,.1588,.2514,.06492,.3347,.1117,-.1059,-.09116,.117,.2343,-.02373,.1608,.05232,-.03543,.134,-.05907,.03536,.1927,-.03482,.176,

.09596,.1244,-.2338,.08949,.01843,-.08171,.2425,.2859,.2753,-.0006216,-.03019,.09221,-.03945,-.2429,-.1581,.02505,.02806,.04627,-.02032,-.4138,.03615,

-.03355,-.02802,-.003832,.1286,.3639,-.016,-.463,.3371,.002581,-.07014,.0003811,-.08927,.1313,-.04961,-.03114,.3597,.1955,.02762,.4708,.02127,.2073,

.5402,.09464,-.3272,-.2989,.008447,-.02628,.1673,.1849,.08197,.1666,-.05906,-.4607,-.529,.04453,-1.426,-.07076,.2593,-.3682,-.1709,-.0573,.02824,

.005923,.0312,-.23,-.1941,.1643,-.04916,.01898,.1963,-.06399,-.1021,-.2232,.01608,-.2818,-.03478,.08008,-.1145,-.0276,.01469,-.04635,-.05678,.007592,

.1631,.2128,.05161,-.1363,-.02962,.1876,-.1572,-.004993,.1499,.004241,-.1512,.1702,.0736,-.07662,.04509,.1297,-.03584,-.01645,.0371,-.1045,.2991,

.09038,.09621,.02029,.1146,-.1386,.2517,-.06575,-.1685,.15,-.06105,.08813,-.2131,.05953,-.2811,-.3003,-.07939,-.5015,.1688,-.02717,.2165,.2789,.2204,

-.1499,-.2407,-.2502,.1944,-.02161,-.01843,-.1076,.07719,-.006464,.06115,.06618,.6043,.01646,-.009835,.7425,.1124,-.02629,-.5526,.02462,-.1691,

-.09704,.02698,.01132,.1523,.0709,.2115,.03061,.1278,-.2012,.1544,-.03146,-.1653,-.06705,.3378,.2634,.09931,.1637,-.065,-.07783,-.1559,-.09412,

-.07263,-.1213,-.1218,.02086,.07971,.1003,-.1298,.2701,.1545,-.2108,.35,.1474,.1682,.2225,.04199,.1313,.004845,.04885,.1163,-.1382,.1363,.1644,.1338,

-.1734,.1379,.1286,.1882,.1869,.2197,-.1979,.03615,-.05895,-.1076,.03671,-.03226,-.01494,-.0874,-.1268,-.2678,-.08652,.0671,.1462,.1245,.1205,-.03666,

-.2614,-.1113,.1472,.1721,.2294,.09791,.001553,.1392,.2624,-.0104,.2035,.0887,.1154,.1253,.2142,-.04791,.108,.04314,-.06489,.1477,.09291,.09193,.2159,

.1955,.1085,.04018,.01394,-.02891,.02591,-.1175,-.463,.1948,.106,.264,.1124,.08192,.01156,.1129,.03423,.1799,-.08829,.0152,.2271,.3143,-.252,.009243,

-.2126,.007033,-.004467,.03865,.3429,-.1352,.2291,-.008142,.06348,.2481,-.1532,.06582,-.2811,-.1252,-.09161,.2226,.6602,-.9624,-.4306,.06765,-.1346,

.2885,-.3779,-.6276,-.2963,-.1478,-.1511,.1814,.1128,.09163,.03183,.08948,-.1932,-.07791,.09778,.07444,-.04196,-.001507,-.0739,.09018,-.04301,.04741,

.1185,.09851,.004802,.2065,.1227,-.1105,.0253,.3489,.1992,-.1922,.1793,-.06045,-.1788,.1685,-.01805,-.0797,-.02965,-.2543,-.1551,.02155,.1432,.1066,

.2373,.09307,-.2504,.09035,-.03685,-.1131,.01262,.1348,-.03906,-.1076,-.001851,-.07631,.00997,-.009015,.04311,-.06028,-.1193,-.04874,-.06089,.2369,

.05794,.05746,.1897,-.0491,.1218,.2546,.02437,-.2162,.07601,.1327,-.023,.05422,.1871,.1131,-.006587,.01467,-.07733,.01631,.2042,.1021,.1522,.2382,

-.1569,.003868,.07585,-.05941,-.0005646,-.07018,.1002,-.01262,.2192,.0184,-.04609,.2728,.08151,.09154,.2131,-.06903,.1524,.1175,-.03046,-.02396,.1714,

-.08796,-.01911,.1979,.06845,.179,.04762,-.06124,-.04768,.1184,.2368,-.1925,.03128,.176,-.1724,.05566,.207,.08855,.03667,.2058,-.06682,.3125,-.05275,

-.1191,.01824,.3629,.01006,-.02403,.002283,.06779,-.05466,.1507,.1014,-.008388,-.01377,.06262,.05123,-.03689,.2826,.01182,.2239,.05612,-.04379,

-.02728,-.0364,.0503,.1279,.05251,.02951,.2703,.2441,.007264,.2518,.006013,.02442,.07891,.02578,-.03402,-.1696,-.08802,.07601,.002228,-.165,.07687,

-.04876,-.01797,.02857,-.03099,-.1735,-.128,.004202,-.1552,-.0355,-.144,-.09458,.04475,-.1297,-.1211,.08121,.05108,.1199,-.05474,-.08851,-.02084,

-.005035,.115,-.1938,-.03291,.03198,-.07667,-.09384,.09988,-.1332,.03587,-.1257,.06376,-.1425,.08529,-.181,-.06213,.1467,.247,-.6568,-.07773,.2211,

.03615,.07844,-.1303,.04626,-.1329,.2496,.3383,-.1668,.1125,.0878,-.1358,-.107,-.02683,.2763,-.404,.3126,-.006291,-.8807,-.2743,.1019,.07291,-.5535,

-.007485,-.1322,.2177,-.2355,-.1035,-.1321,-.02967,.1265,.1423,-.1413,-.007033,.09528,.07155,.133,-.004503,-.1091,.1074,-.05566,.08405,-.04,.06901,

.146,.1509,-.1477,-.1074,-.06712,-.1035,.1558,-.01434,-.1077,-.07223,-.08966,.06623,-.1416,-.1514,-.16,.08415,.2174,.0248,-.4657,.09616,.1058,.03349,

-.007815,.01628,.1824,-.1702,.2038,.3762,-.1476,.2266,.2536,-.1392,-.0738,.05997,.01788,-.2358,.4357,.09222,-1.021,-.4801,.1635,.1714,-.626,-.0692,

-.2266,-.03548,-.1461,.1994,-.056,-.01021,.6714,.1713,-.1806,.1314,.1556,.1006,-.2537,.1917,.2742,-.3914,.1388,.1508,-.1673,.1441,.1681,.134,.1943,

.3949,-.1638,.06297,.8813,.1479,-.133,-.03304,.5458,.2243,.1888,.1776,.2126,-.1375,.09675,-.03395,.5681,.1173,-.02138,-.02695,.1642,-.02154,-.172,

.1271,.2152,-.403,.04888,-.01345,-.1126,.1024,-.03712,.1403,-.0197,.523,-.5341,.09073,.9788,.4156,-.0488,.04964,.5682,-.02859,.06679,.1757,.08257,

.01837,-.1361,.0261,.1036,-.1248,-.1385,.1167,.0682,-.02997,.02678,.002957,-.1351,-.1281,.1438,-.04377,-.08545,-.01517,-.1074,-.05146,-.1606,.09826,

.04474,-.06123,-.04792,.05163,-.04913,.02016,.0447,-.1208,.07963,.06031,.1278,-.1045,.125,.2786,-.6468,-.04693,.238,-.06157,.09415,.1763,.2432,-.0939,

.2291,.2457,-.1175,.1503,.1287,-.02649,.09083,-.1742,.2241,-.3983,.5519,.03285,-.9884,-.5154,.2276,.02743,-.3556,-.212,-.1185,-.02128,-.07939,.07252,

.07445,-.1319,.5634,.258,-.1173,.03626,.03572,.1165,.04728,.08689,.08786,-.3685,.2391,.06264,.1202,.1842,.2381,.2151,-.05538,.4086,-.4279,.1668,.7482,

.3596,-.1585,-.101,.6765,.1178,.1296,.1822,.03804,.05762,-.0894,.03363,-.03706,.1137,.142,.141,.007302,.09572,-.1622,-.09522,.02901,.0009053,-.1274,

-.07185,-.07582,-.1608,.01548,.1107,.06588,-.07713,-.1491,-.131,.003011,.1117,-.06574,-.08833,-.08659,-.01405,-.1542,-.1432,.1598,-.117,-.05841,

-.06119,-.149,-.07134,.03169,-.0763,-.02469,-.0007765,-.191,.07164,.1082,.08703,-.01377,.0893,-.1342,-.07169,-.0539,-.08823,.04419,-.04337,-.05575,

-.08472,-.1524,-.05489,-.1269,.09972,.08676,.1579,-.08819,-.01683,-.01683,.1913,.1772,-.1836,.3864,-.07095,-.06647,.1556,.1163,.1566,.05212,.07048,

.01985,-.3686,.2181,.1373,-.09263,.2018,.08706,.1633,.1325,.7367,-.66,-.03412,.9082,.3985,-.2458,.2454,.6466,.2485,-.03045,.1056,.03639,-.03928,.1342,

.09757,-.4095,-.04053,.2186,.1478,.005466,-.06451,-.05458,-.07583,-.006317,.3371,-.04312,.1205,.03382,.0602,.07275,-.05264,.06438,-.3383,.692,-.07431,

-.8841,-.3382,.02921,.2901,-.5826,.2386,-.08376,-.02993,-.1412,-.06425,.1026,-.04706,.5651,.2042,-.07192,.03465,.1975,-.02823,.07321,.02884,-.0295,

-.6799,.1324,.00249,.05593,.2204,.09382,-.01237,.06473,.5529,-.8579,-.08523,.729,.453,.0311,.06833,.5444,.206,-.007311,-.03777,-.06106,-.0551,.08797,

-.2789,.4334,.2096,-.09018,-.006459,.05813,.04483,-.1705,.09698,.2184,-.3314,.1588,-.06951,.03429,.1419,.0603,-.06264,.1674,.6449,-.3982,.1586,.865,

.3602,-.1092,.2121,.6444,-.02621,.1018,.1435,.08459,-.04445,.08764,-.01142,.4944,.09951,-.05217,.06583,.08765,-.1197,-.02809,.08484,.1325,-.3538,

.1695,-.1192,.005257,.175,.0668,-.05035,.04806,.3805,-.5812,-.04782,.9721,.4874,.02414,.125,.7455,.1718,.2216,.03008,.07259,.07689,.1107,-.1056,

-.01371,.1774,.2016,.1032,.1865,.191,-.149,-.136,-.07531,.2865,.06949,.03564,.09338,-.005547,-.3313,-.01996,-.3695,.2652,.2857,.0496,-.2811,.2592,

.002069,-.02703,.4346,-.3818,.5096,.3267,.4488}; static float LAST[2*FEATS+1];

static void feats(const Side&s,float*x){

  static const int T[6]={1,3,6,10,15,20}; auto lg=[](double v){ return (float)(std::log1p(std::max(0.0,v))/7.5); };

  int i=0; for(int t:T) x[i++]=lg(s.c.at(t));

  double have=s.c.at(std::max(1.0,s.at)); x[i++]=(float)(s.c.len(10)/12); x[i++]=lg(s.in); x[i++]=(float)(std::min(s.in,30.0)/30);

  x[i++]=(float)(s.in>0?s.at/15:0); x[i++]=(float)(s.busy/20); x[i++]=(float)(s.room/72); x[i++]=(float)(s.cells/72); x[i++]=(float)(s.junk/30);

  x[i++]=s.in>0?lg(have):0; x[i++]=(float)(s.in>0?std::tanh((have-s.in)/(0.25*std::max(have,s.in)+10)):0); x[i++]=s.in>0?1:0; }

static double net(const float*a,const float*b){

  const float*w=NET; float h[HID1],k[HID2],o=0;

  for(int j=0;j<HID1;j++){ float v=0; for(int i=0;i<FEATS;i++) v+=w[i]*a[i]+w[FEATS+i]*b[i]; w+=2*FEATS; h[j]=v; }

  for(int j=0;j<HID1;j++) h[j]=std::max(0.f,h[j]+*w++);

  for(int j=0;j<HID2;j++){ float v=0; for(int i=0;i<HID1;i++) v+=w[i]*h[i]; w+=HID1; k[j]=v; }

  for(int j=0;j<HID2;j++) k[j]=std::max(0.f,k[j]+*w++);

  for(int j=0;j<HID2;j++) o+=*w++*k[j];

  return o; }

static double judge(const Side&me,const Side&foe,float*x){ feats(me,x); feats(foe,x+FEATS); return 1/(1+std::exp(net(x+FEATS,x)-net(x,x+FEATS))); }

extern "C" void set_net(const float*w,int n){ std::copy(w,w+std::min(n,NETSIZE),NET); }

extern "C" int net_size(){ return NETSIZE; }

extern "C" void last_features(float*x){ std::copy(LAST,LAST+2*FEATS+1,x); }   // last entry: 1 if a decision was recorded

enum Plan { BUILD,MAIN,FINISH,CANCEL,PUNISH,HARASS,DESPERATE,SAVE,DOOMED };

struct Other { Board b; int pending,busy; int pairs[6]; };         // busy = my pieces until their running chain ends

// P_STEP = pieces a player can place while one chain link resolves (chain time / piece time)

static int room(const Board&b){ return 6*(12-height(b.occ(),2)); }   // garbage that fills the third column


// in: 36 cells, 6 pair colours, incoming, turns, enemies, then per other board (2 enemies + partner):

//     exists, 36 cells, pending, busy, 6 next colours (-1 unknown); then my pieces 4-6 (-1 unknown),

//     then all-clear bonus waiting: mine, first enemy's.   opt: samples, threads, ms, seed, width, depth, early

extern "C" int decide(const int*in,const int*opt,int*out){

  auto read=[](const int*p){ Board b; for(int c=0;c<6;c++) for(int x=0;x<6;x++) b.c[c]|=((u128)(unsigned)p[c*6+x])<<(16*x); return b; };

  Query q; q.me=read(in); std::copy(in+36,in+42,q.pairs); q.incoming=in[42]; q.turns=in[43];

  std::vector<Other> foes; Other mate{Board(),0,0,{}}; bool has_mate=false;

  for(int i=0;i<3;i++){ const int*p=in+44+i*45; if(!p[0]) continue; Other o{read(p+1),p[37],p[38],{}}; std::copy(p+39,p+45,o.pairs); if(i<2) foes.push_back(o); else { mate=o; has_mate=true; } }

  std::copy(in+44+3*45,in+44+3*45+6,q.ahead); const int bonus=in[185]?ALL_CLEAR:0,foebonus=in[186]?ALL_CLEAR:0;

  q.samples=opt[0]; q.threads=opt[1]; q.end=Clock::now()+std::chrono::milliseconds(opt[2]); q.seed=(unsigned)opt[3];

  q.width=opt[4]; q.depth=std::min(opt[5],24); bool early=opt[6];


  // every line of the visible pieces

  std::vector<Node> level={{q.me,0,-1,q.incoming}},next; std::vector<Attack> best; std::unordered_set<uint64_t> dup;

  Node stall; double stall_v=-1e18; int stall_m=-1;

  for(int d=0;d<KNOWN;d++){

    next.clear(); dup.clear(); bool same=q.pairs[d*2]==q.pairs[d*2+1];

    for(auto&n:level) for(int r=0;r<(same?2:4);r++) for(int x=0;x<6;x++){

      Node m; int ch,g; if(!step(q,n,&q.pairs[d*2],x,r,d,m,ch,g)) continue;

      if(d==0){ double v=-10*height(m.b.occ(),2)+bits(m.b.occ())*-1.0; if(v>stall_v){ stall_v=v; stall_m=m.first; } }

      if(ch){ Attack a; a.first=m.first; a.depth=d; a.chain=ch; a.garbage=g; a.pending=m.pending; a.b=m.b; best.push_back(a); }

      if(!dup.insert(hashb(m.b)^((uint64_t)(m.first+1)*0x9E3779B97F4A7C15ULL)).second) continue;

      if(d==KNOWN-1) m.s=evaluate(m.b)+m.bias;

      next.push_back(m);

    }

    level.swap(next);

  }

  auto done=[&](int m,int plan,int chain,int g,double expect){ out[0]=plan; out[1]=chain; out[2]=g; out[3]=(int)expect; return m; };

  // keep the strongest attack per first move, depth and size class

  std::sort(best.begin(),best.end(),[](const Attack&a,const Attack&b){ return a.garbage*(1-0.03*a.depth)>b.garbage*(1-0.03*b.depth); });

  if(best.size()>400){ // big ones, plus a spread of small ones

    std::vector<Attack> t(best.begin(),best.begin()+200); for(size_t i=200;i<best.size();i+=std::max<size_t>(1,(best.size()-200)/200)) t.push_back(best[i]); best.swap(t); }

  for(auto&a:best){ a.after=potential(a.b,2,true); a.garbage+=bonus; }

  Pot mine=potential(q.me,2,true); double keep_now=mine.score/POINTS_PER_GARBAGE;

  int total=bits(q.me.occ()), h2=height(q.me.occ(),2);


  struct Model { double answer[MAXT+1]; int room; bool busy; }; std::vector<Model> fm;

  if(early&&!(P[P_PLAY]>0&&foes.size()==1)) for(auto&f:foes){ Model m; answers(f.b,f.pairs,q.seed,q.threads,m.answer); m.room=room(f.b); m.busy=f.busy>0; fm.push_back(m); }

  // garbage that really lands on foe i if I send `net`, given the time they get to answer

  auto lands=[&](int i,double net,int chain,int depth){

    int t=std::max(0,std::min(MAXT,(int)std::ceil(depth+chain*P[P_STEP]-foes[i].busy)));

    double answer=P[P_ANSWER]*fm[i].answer[t];

    return net+foes[i].pending-answer; };


  LAST[2*FEATS]=0; bool play=early&&P[P_PLAY]>0&&foes.size()==1; double waiting=0,firing=0;

  if(play){                                            // compare every attack with keeping it, on the real clock

    const Other&f=foes[0]; const int G=std::max(1,std::min(12,(int)P[P_FORKS])),GW=(int)P[P_FORKWIDTH]; int known[12]; std::copy(q.pairs,q.pairs+6,known); std::copy(q.ahead,q.ahead+6,known+6);

    int theirs[12]; std::copy(f.pairs,f.pairs+6,theirs); std::fill(theirs+6,theirs+12,-1);

    static Curve FRESH; static std::once_flag once; std::call_once(once,[&]{ std::vector<Curve> v(12); spread(12,q.threads,[&](int i){ grow(Board(),nullptr,24,14,77+i,v[i]); }); FRESH=mix(v.data(),12); });

    std::vector<Curve> cv(2*G); spread(2*G,q.threads,[&](int i){ if(i<G) grow(q.me,known,SPAN,GW,q.seed+i*31u,cv[i]); else grow(f.b,theirs,SPAN,GW,q.seed+i*57u,cv[i],P[P_CLIMB]>0); });

    Curve M=mix(cv.data(),G),F=mix(cv.data()+G,G); for(int d=0;d<=SPAN;d++){ M.g[d]=M.g[d]*P[P_TRUST]+(M.c[d]>=1?bonus:0); F.g[d]=F.g[d]*P[P_FOE]+(F.c[d]>=1?foebonus:0); }

    Duel du; du.fresh=FRESH; du.myroom=room(q.me); du.foeroom=room(f.b);

    double in=q.incoming,busy=f.busy,due=std::max(0,q.turns)+1;      // my last piece before it lands is number `due`

    // chance to win if I send g with a chain of c links at piece s, keeping a board that grows like `left`

    auto fire=[&](double g,double c,double s,const Curve&left,double own,const Curve*hurt=nullptr){

      double e=s+c*P[P_STEP],net=g-in; if(net<0) return -net<6?std::min(0.5,du.race(left,F,e-busy-net*P[P_ROWCOST])):1-Duel::hit(-net,own);

      return du.sent(net+f.pending,e-busy,left,F,e-busy,du.foeroom,own,hurt); };

    // the same board with n garbage dropped on it; false if that kills

    auto bury=[&](Board b,const int*next,int n,double trust,double add,unsigned seed,Curve&o,bool climb){

      Curve v[2]; for(int i=0;i<2;i++){ Board t=b; int left=drop_garbage(t,n,seed+i*77u); if(dead(t)) return false; if(left) drop_garbage(t,left,seed+i*78u); if(dead(t)) return false; grow(t,next,18,10,seed+i,v[i],climb); }

      o=mix(v,2); for(int d=0;d<=SPAN;d++) o.g[d]=o.g[d]*trust+(o.c[d]>=1?add:0); return true; };

    if(in>0){                                          // answer later, or take it

      Curve h; if(in>=3&&in<=36&&P[P_BURN]>0) waiting=bury(q.me,known,(int)in,P[P_TRUST],bonus,q.seed+5,h,false)?du.race(h,F,-busy)*0.98:0.03;

      else waiting=in<18?du.race(M,F,-busy+in*P[P_ROWCOST])*0.98:1-Duel::hit(in,du.myroom);

      for(int s=2;s<=(int)due&&s<=SPAN;s++) waiting=std::max(waiting,fire(M.at(s),M.len(s),s,FRESH,du.myroom)-0.003*s); }

    else waiting=du.race(M,F,-busy,1+(int)P[P_LATER]);     // firing with this very piece is not waiting

    auto keepv=[](const Attack&a){ return a.after.score-300*a.depth+(a.b.occ()?0:20000); };

    std::vector<std::pair<double,int>> o; std::vector<int> pickd;

    for(size_t i=0;i<best.size();i++){ auto&a=best[i]; if(in>0&&a.depth+1>due) continue; if(a.garbage<1) continue;

      o.push_back({fire(a.garbage,a.chain,a.depth+1,FRESH,room(a.b))-P[P_DELAY]*a.depth,(int)i}); }

    std::sort(o.begin(),o.end(),[](auto&a,auto&b){ return a.first>b.first; });

    for(size_t i=0;i<o.size()&&i<5;i++) pickd.push_back(o[i].second);

    std::sort(o.begin(),o.end(),[&](auto&a,auto&b){ return keepv(best[a.second])>keepv(best[b.second]); });

    for(size_t i=0;i<o.size()&&pickd.size()<10;i++) if(std::find(pickd.begin(),pickd.end(),o[i].second)==pickd.end()) pickd.push_back(o[i].second);

    std::vector<double> val(pickd.size()); std::vector<Curve> lefts(pickd.size());

    spread((int)pickd.size(),q.threads,[&](int i){ auto&a=best[pickd[i]]; Curve l; int rest[12]; std::fill(rest,rest+12,-1); std::copy(known+2*(a.depth+1),known+12,rest);

      grow(a.b,rest,20,8,q.seed+i*91u,l); for(int d=0;d<=SPAN;d++) l.g[d]=l.g[d]*P[P_TRUST]+(l.c[d]>=1&&!a.b.occ()?ALL_CLEAR:0); lefts[i]=l; Curve h; bool use=false; int net=(int)(a.garbage-in+f.pending);

      if(P[P_BURN]>0&&net>=3&&net<=36){ if(bury(f.b,theirs,net,P[P_FOE],foebonus,q.seed+i*17u,h,P[P_CLIMB]>0)) use=true; else { h=Curve(); std::fill(h.g,h.g+SPAN+1,0.0); std::fill(h.c,h.c+SPAN+1,0.0); use=true; } }

      val[i]=fire(a.garbage,a.chain,a.depth+1,l,room(a.b),use?&h:nullptr)-P[P_DELAY]*a.depth; });      // a planned attack must not slip forever

    if(P[P_JUDGE]>0||P[P_EXPLORE]>0){                   // same candidates, valued by the network

      auto junk=[](const Board&b){ return (double)bits(b.c[5]); };

      Side me,foe; me.c=M; me.in=in; me.at=in>0?due:0; me.busy=1; me.room=room(q.me); me.cells=bits(q.me.occ()); me.junk=junk(q.me);

      foe.c=F; foe.in=f.pending; foe.at=f.pending?1:0; foe.busy=busy; foe.room=room(f.b); foe.cells=bits(f.b.occ()); foe.junk=junk(f.b);

      std::vector<std::vector<float>> x(val.size()+1,std::vector<float>(2*FEATS)); std::vector<double> v(val.size()+1);

      v.back()=judge(me,foe,x.back().data());

      for(size_t i=0;i<val.size();i++){ auto&a=best[pickd[i]]; Side m=me,o=foe; double e=a.depth+1+a.chain*P[P_STEP],sent=a.garbage-in;

        m.c=lefts[i]; m.in=std::max(0.0,-sent); m.at=m.in>0?std::max(e,due):0; m.busy=e; m.room=room(a.b); m.cells=bits(a.b.occ()); m.junk=junk(a.b);

        if(sent>0){ o.in+=sent; o.at=e; }

        v[i]=judge(m,o,x[i].data()); }

      size_t pick=v.size()-1; std::mt19937 dice(q.seed^0x5bd1e995u); bool roll=dice()%10000<P[P_EXPLORE]*10000;

      if(P[P_JUDGE]>0) for(size_t i=0;i<val.size();i++) if(v[i]-P[P_DELAY2]*best[pickd[i]].depth>v[pick]+(pick==v.size()-1?P[P_EDGE3]:0)) pick=i;

      if(!(P[P_JUDGE]>0)){ int b=-1; for(size_t i=0;i<val.size();i++) if(b<0||val[i]>val[b]) b=(int)i;

        if(b>=0&&val[b]>waiting+(in>0?0:best[pickd[b]].garbage<30?P[P_EDGE2]:P[P_EDGE])) pick=b; }

      if(roll) pick=dice()%2?v.size()-1:dice()%v.size();

      std::copy(x[pick].begin(),x[pick].end(),LAST); LAST[2*FEATS]=1;

      out[4]=(int)(1000*(pick<val.size()?v[pick]:0)); out[5]=(int)(1000*v.back()); out[6]=(int)M.at(1); out[7]=(int)M.at(12); out[8]=(int)F.at(1); out[9]=(int)F.at(12);

      if(pick<val.size()){ auto&a=best[pickd[pick]]; return done(a.first,in>0?CANCEL:a.garbage<30?HARASS:v[pick]>0.8?FINISH:MAIN,a.chain,a.garbage,0); }

      val.clear(); }

    int bi=-1; for(size_t i=0;i<val.size();i++) if(bi<0||val[i]>val[bi]) bi=(int)i;

    if(bi>=0) firing=val[bi];

    if(!val.empty()||!LAST[2*FEATS]){ out[4]=(int)(1000*firing); out[5]=(int)(1000*waiting); }

    out[6]=(int)M.at(1); out[7]=(int)M.at(12); out[8]=(int)F.at(1); out[9]=(int)F.at(12);

    if(bi>=0&&firing>waiting+(in>0?0:best[pickd[bi]].garbage<30?P[P_EDGE2]:P[P_EDGE])){ auto&a=best[pickd[bi]];

      int plan=in>0?CANCEL:a.garbage<30?HARASS:firing>0.8?FINISH:MAIN; return done(a.first,plan,a.chain,a.garbage,0); }

  }

  if(early&&!foes.empty()&&!play){

    // 1. an attack nobody can answer: finish the game with the cheapest one

    const Attack*pick=nullptr; double pv=-1e18;

    for(auto&a:best){ if(a.pending>MAX_DROP/2) continue; double net=a.garbage-q.incoming; if(net<=0) continue; int kills=0;

      for(size_t i=0;i<foes.size();i++) kills+=lands(i,net,a.chain,a.depth)>=fm[i].room*P[P_MARGIN];

      if(!kills) continue;

      double v=1000*kills-60*a.depth+std::min(net,200.0)*0.5+std::min(200.0,(double)a.after.score/POINTS_PER_GARBAGE); if(v>pv){ pv=v; pick=&a; } }

    if(pick) return done(pick->first,FINISH,pick->chain,pick->garbage,0);

  }

  // 2. garbage is coming: cancel it, spending as little of the board as possible

  if(q.incoming>0&&!play){

    const Attack*pick=nullptr; double pv=-1e18; bool small=q.incoming<=6&&h2<=8;

    for(auto&a:best){ if(a.depth>q.turns) continue; double left=std::max(0,q.incoming-a.garbage); if(left>6) continue;

      double after=a.after.score/(double)POINTS_PER_GARBAGE;

      if(small&&after<P[P_KEEP]*keep_now) continue;         // a row of garbage is cheaper than the main chain

      double sent=std::max(0,a.garbage-q.incoming);

      double v=std::min(after,150.0)+std::min(sent,60.0)*0.8-left*6-4*a.depth; if(v>pv){ pv=v; pick=&a; } }

    // there is still time: grow the answer instead of spending it now

    bool wait=early&&q.turns>=P[P_WAIT]&&total<P[P_FULLWAIT]&&h2<11;

    if(pick&&!wait) return done(pick->first,CANCEL,pick->chain,pick->garbage,0);

    if(!wait&&!small&&q.incoming>=room(q.me)-6){                   // cannot cover it all and would die: cancel what we can

      for(auto&a:best) if(a.depth<=q.turns){ double v=a.garbage-3*a.depth+0.2*room(a.b); if(v>pv){ pv=v; pick=&a; } }

      if(pick) return done(pick->first,DESPERATE,pick->chain,pick->garbage,0);

    }

  }

  if(early&&!foes.empty()&&!q.incoming&&!play){

    const Attack*pick=nullptr; double pv=-1e18; int plan=0;

    bool save=P[P_SHARED]>0&&has_mate&&(mate.pending>=room(mate.b)-12&&mate.pending>0);

    for(auto&a:best){ double after=a.after.score/(double)POINTS_PER_GARBAGE;

      for(size_t i=0;i<foes.size();i++){

        double l=lands(i,a.garbage,a.chain,a.depth);

        // 3. they are mid-chain, buried or empty-handed: a big hit now sticks

        if(l>=P[P_PUNISH]){

          double v=std::min(l,40.0)+0.5*std::min(after,100.0)-6*a.depth; if(v>pv){ pv=v; pick=&a; plan=PUNISH; } }

        // 4. small attack that costs nothing

        if(a.depth==0&&a.garbage>=P[P_HARASS]&&after>=P[P_KEEP]*std::max(keep_now,12.0)&&l>=P[P_HARASS]){

          double v=std::min(l,30.0)*0.5+0.3*std::min(after,100.0); if(v>pv){ pv=v; pick=&a; plan=HARASS; } }

        // 5. partner is about to die. Only helps where partners share one garbage queue (P_SHARED)

        if(save&&a.garbage>=12&&a.depth==0){ double v=std::min(a.garbage,60)+20; if(v>pv){ pv=v; pick=&a; plan=SAVE; } }

      } }

    if(pick) return done(pick->first,plan,pick->chain,pick->garbage,0);

  }

  const Attack*top=nullptr; for(auto&a:best) if(!top||a.garbage*(1-0.03*a.depth)>top->garbage*(1-0.03*top->depth)) top=&a;

  if(level.empty()){

    if(top) return done(top->first,DESPERATE,top->chain,top->garbage,0);

    return done(stall_m<0?2:stall_m,DOOMED,0,0,0);

  }

  // 6. nearly full with garbage about to land: fire before the trigger is buried

  double full=!q.incoming?P[P_FULL]:early&&q.turns>=P[P_WAIT]?P[P_FULLWAIT]:P[P_BURIED]-std::min(q.incoming,MAX_DROP);

  if(top&&top->chain>=2&&total>=full)

    return done(top->first,MAIN,top->chain,top->garbage,0);

  Build r=build(q,level);

  // hold a finished main chain while they could still answer it: whoever fires second has the last word

  bool hold=false;

  if(play) hold=total<P[P_FULL]&&h2<11;                 // the comparison above already said: not yet

  else if(top&&early&&!foes.empty()&&!q.incoming&&total<P[P_HOLD]&&h2<10){ hold=true;

    for(size_t i=0;i<foes.size();i++) if(lands(i,top->garbage,top->chain,top->depth)>=std::min(30,fm[i].room)) hold=false; }

  // 7. main chain: nothing bigger is in sight

  if(!hold&&top&&top->chain>=2&&worth(top->garbage)>=P[P_FIRE]*r.expect&&(total>=40||worth(top->garbage)>=P[P_SAT]||h2>=9))

    return done(top->first,MAIN,top->chain,top->garbage,r.expect);

  int m=-1; double bv=-1; for(int i=0;i<32;i++) if(r.alive[i]&&r.v[i]>bv){ bv=r.v[i]; m=i; }

  if(bv<=0){ if(top) return done(top->first,DESPERATE,top->chain,top->garbage,0);

    double s=-1e18; for(auto&n:level) if(n.s>s){ s=n.s; m=n.first; } }

  return done(m,BUILD,0,0,r.expect);

}


// ---------------------------------------------------------------- helpers for Python

extern "C" int rules_place(int*cells,int a,int k,int x,int r,int*score){

  Board b; for(int c=0;c<6;c++) for(int i=0;i<6;i++) b.c[c]|=((u128)(unsigned)cells[c*6+i])<<(16*i);

  *score=0; int n=place(b,a,k,x,r,score);

  for(int c=0;c<6;c++) for(int i=0;i<6;i++) cells[c*6+i]=(int)((unsigned)(b.c[c]>>(16*i))&0xFFFF);

  return n;

}

// Same, but trusts the caller that the spot can be reached (floor kicks and quick turns over tall columns).

extern "C" int rules_place_free(int*cells,int a,int k,int x,int r,int*score){

  Board b; for(int c=0;c<6;c++) for(int i=0;i<6;i++) b.c[c]|=((u128)(unsigned)cells[c*6+i])<<(16*i);

  int cx=x+DX[r]; *score=0; if(x<0||x>5||cx<0||cx>5) return -1;

  if(r==2){ add(b,cx,k); add(b,x,a); } else { add(b,x,a); add(b,cx,k); }

  int n=resolve(b,score);

  for(int c=0;c<6;c++) for(int i=0;i<6;i++) cells[c*6+i]=(int)((unsigned)(b.c[c]>>(16*i))&0xFFFF);

  return dead(b)?-1:n;

}

extern "C" int rules_resolve(int*cells,int*score){

  Board b; for(int c=0;c<6;c++) for(int i=0;i<6;i++) b.c[c]|=((u128)(unsigned)cells[c*6+i])<<(16*i);

  *score=0; int n=resolve(b,score);

  for(int c=0;c<6;c++) for(int i=0;i<6;i++) cells[c*6+i]=(int)((unsigned)(b.c[c]>>(16*i))&0xFFFF);

  return n;

}

extern "C" int rules_garbage(int*cells,int n,unsigned seed){

  Board b; for(int c=0;c<6;c++) for(int i=0;i<6;i++) b.c[c]|=((u128)(unsigned)cells[c*6+i])<<(16*i);

  n=drop_garbage(b,n,seed);

  for(int c=0;c<6;c++) for(int i=0;i<6;i++) cells[c*6+i]=(int)((unsigned)(b.c[c]>>(16*i))&0xFFFF);

  return dead(b)?-1:n;

}

extern "C" void set_param(int i,double v){ if(i>=0&&i<P_COUNT) P[i]=v; }

extern "C" double get_param(int i){ return P[i]; }

// Biggest garbage the given pieces can fire from this board.

extern "C" int best_attack(const int*cells,const int*pairs,int n){

  Board b0; for(int c=0;c<6;c++) for(int i=0;i<6;i++) b0.c[c]|=((u128)(unsigned)cells[c*6+i])<<(16*i);

  std::vector<Board> level={b0},next; int best=0;

  for(int d=0;d<n;d++){ next.clear(); std::unordered_set<uint64_t> dup;

    for(auto&b:level) for(int r=0;r<4;r++) for(int x=0;x<6;x++){ Board m=b; int s=0,c=place(m,pairs[2*d],pairs[2*d+1],x,r,&s); if(c<0) continue;

      best=std::max(best,s/POINTS_PER_GARBAGE); if(d<n-1&&dup.insert(hashb(m)).second) next.push_back(m); }

    level.swap(next); }

  return best;

}

extern "C" double net_value(const float*x){ return 1/(1+std::exp(net(x+FEATS,x)-net(x,x+FEATS))); }
