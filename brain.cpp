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
  static int resolve(Board&b,int*score=nullptr,int only=-1){   // only: the one colour that can start it, if known
    Lanes c[6]; for(int i=0;i<6;i++) c[i]=lanes(b.c[i]);
    int id[5],in=0; for(int i=0;i<5;i++) if(b.c[i]) id[in++]=i;   // only the colours in play
    const bool junk=b.c[5]!=0; const Lanes vis=lanes(VIS);
    int chain=0;
    for(;;chain++){
      Lanes gone{}; int colours=0,group=0,n=0;
      for(int j=0;j<in;j++){ int i=id[j]; if(only>=0&&!chain&&i!=only) continue;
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
    P_PLAY,P_TRUST,P_EDGE,P_ROWCOST,P_SOFT,P_FOE,P_BURY,P_NOISE,P_BURN,P_FORKS,P_FORKWIDTH,P_DELAY,P_ROUNDS,P_EDGE2,P_NONE,P_FADE,P_CLIMB,P_LATER,P_JUDGE,P_EXPLORE,P_DELAY2,P_EDGE3,P_OVER,P_ROLLS,P_CLOSE,P_POKE,P_POKEKEEP,P_VALUE,P_VWASTE,P_HANDW,P_POINTS,P_POKELO,P_POKEHI,P_ROLLW,P_ROLLCUT,P_ROLLGROW,P_ROLLBUILD,P_ROLLMIN,P_STAGE,P_STAGEK,P_GUESS,P_SHORT,P_SHORTLEAF,P_TAX,P_SHY,P_MINHIT,P_EMPTY,P_SEE,P_SEEFOE,P_ONELINE,P_COUNT };
  static double P[P_COUNT]={ 231.9,69.57,42.7,.004237,0,3.027,25.13,60,100,0.90,1e9,5,0.85,1.0,.6809,63.72,74,1.15,36,60,2,76,54,0.2,0,0,0,.01088,1.8,
    53.97,29.72,42.99,52.24,120.5,1,-0.2725,1.589,-0.1267,-2.649,-1.162,.2299,
    1,0.9,0.02,0.35,0.5,1.0,60,0.2,1,3,14,0.02,3,0.08,0.3,0,1,0,1,0,0.005,-0.01,1,
    16,0.15,0,0.7,0,75,0,2.644,6,60,8,16,4,0,12,0,4,0,.3,1,0,0,0,0,12,12,1};
  static thread_local bool QUICK=false;                  // a player inside a playout: searches less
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
    int n=any(poppers(lanes(b.c[a]&VIS))|(a==k?Lanes{}:poppers(lanes(b.c[k]&VIS))))?resolve(b,score):0;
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
          Board t=b; t.c[c]=m; int s=0,n=resolve(t,want_score||P[P_POINTS]>0?&s:nullptr,c);
          double v=n*P[P_CHAIN]+s*P[P_POINTS]/70-need*P[P_NEED]+h[x]*P[P_HIGH]+(P[P_CHI]!=0?P[P_CHI]*stretch(h,x):0);
          if(v>p.v){ p.second=p.v; p.v=v; p.chain=n; p.need=need; } else if(v>p.second) p.second=v;
          if(s>p.score) p.score=s;
          break;
        }
      }
    }
    return p;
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
    Pot p=potential(b,QUICK?2:3,false);
    return s+p.v+P[P_SECOND]*p.second;
  }
  static const int KNOWN=3;
  struct Node { Board b; double s; int first,pending; double bias=0,t=0; };   // t = time used, in placements
  struct Attack { int first=-1,depth=0,chain=0,garbage=0,pending=0; Pot after; Board b; };
  static const int FAR=12;                               // how many pairs beyond the visible three can be known
  struct Query {
    Board me; int pairs[6],ahead[2*FAR]; int incoming,turns;   // garbage on its way, and pieces I can place before it lands
                                                      // ahead: my pieces 4-15 if the opponent already showed them, else -1
    int width,depth,samples,threads; Clock::time_point end; unsigned seed;
  };
  static uint64_t hashb(const Board&b){ uint64_t h=1469598103934665603ULL;
    for(int i=0;i<6;i++){ h=(h^(uint64_t)b.c[i])*0x9E3779B97F4A7C15ULL; h^=h>>29; h=(h^(uint64_t)(b.c[i]>>64))*0xBF58476D1CE4E5B9ULL; h^=h>>32; } return h; }



  // Place a piece, cancel garbage with the chain, let what is left land.
  static bool step(const Query&q,const Node&n,const int*pair,int x,int r,int depth,Node&m,int&chain,int&garbage){
    m=n; int score=0; chain=place(m.b,pair[0],pair[1],x,r,&score); if(chain<0) return false;
    garbage=score/POINTS_PER_GARBAGE;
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
  // An answer that does not cover the attack is worth less than its size.
  static double answer(const Query&q,int g,double part){ return worth(g)*(q.incoming>0&&g<q.incoming?part:1); }
  // One random future: best chain each first move can reach.
  static void future(const Query&q,const std::vector<Node>&start,const int*known,int from,int unit,unsigned seed,double*out){
    std::mt19937 rng(seed); int f[2*24]; 
    bool used[5]={0}; int cols[5],nc=0;
    for(int c=0;c<5;c++){ used[c]=q.me.c[c]!=0; for(int i=0;i<6;i++) used[c]|=q.pairs[i]==c; if(used[c]) cols[nc++]=c; }
    for(int c=0;c<4&&nc<4;c++) if(!used[c]) cols[nc++]=c;
    for(int i=0;i<q.depth*2;i++){ int r=cols[rng()%nc]; f[i]=i<KNOWN*2?known[i]:i<(KNOWN+FAR)*2&&q.ahead[i-KNOWN*2]>=0?q.ahead[i-KNOWN*2]:r; }
    if(P[P_LOOP]>0&&unit<6&&nc==4){                      // six fixed futures that hold every mixed pair equally often
      static const int loop[6][4]={{0,1,2,3},{0,2,1,3},{0,3,1,2},{1,2,0,3},{1,3,0,2},{2,3,0,1}};
      for(int i=from*2;i<q.depth*2;i++) if(i>=(KNOWN+FAR)*2||q.ahead[i-KNOWN*2]<0) f[i]=cols[loop[unit][(i-from*2)%4]]; }
    std::vector<Node> beam=start,next; std::unordered_set<uint64_t> dup;
    for(int d=from;d<q.depth&&!beam.empty();d++){
      next.clear(); dup.clear();
      bool same=f[d*2]==f[d*2+1];
      for(auto&n:beam) for(int r=0;r<(same?2:4);r++) for(int x=0;x<6;x++){
        Node m; int ch,g; if(!step(q,n,&f[d*2],x,r,d,m,ch,g)) continue;
        if(ch){ out[m.first]=std::max(out[m.first],answer(q,g,P[P_SHORT])*std::max(0.05,1-P[P_SPEED]*d)*(q.incoming&&d>q.turns?P[P_LATE]:1)); if(ch>2&&!m.pending) continue; }
        if(!dup.insert(hashb(m.b)).second) continue;
        m.s=evaluate(m.b)+m.bias-P[P_WASTE]*(ch>0); next.push_back(m);
      }
      size_t keep=std::min(next.size(),(size_t)q.width);
      std::nth_element(next.begin(),next.begin()+keep,next.end(),[](const Node&a,const Node&b){return a.s>b.s;});
      next.resize(keep); beam.swap(next);
    }
    for(auto&n:beam){ out[n.first]=std::max(out[n.first],0.01);
      Pot p=potential(n.b,3,true); out[n.first]=std::max(out[n.first],P[P_LEAF]*(q.incoming?P[P_LATE]:1)*answer(q,p.score/POINTS_PER_GARBAGE,P[P_SHORTLEAF])); }
  }
  static Build build(const Query&q,const std::vector<Node>&level){
    Build r; std::fill(r.v,r.v+32,0.0); std::fill(r.alive,r.alive+32,false);
    for(auto&n:level) r.alive[n.first]=true;
    std::vector<Node> start=level; size_t keep=std::min(start.size(),(size_t)q.width*2);
    std::partial_sort(start.begin(),start.begin()+keep,start.end(),[](const Node&a,const Node&b){return a.s>b.s;});
    start.resize(keep);
    std::vector<std::vector<double>> res(q.samples); std::atomic<int> unit{0}; int upto=q.samples;
    auto work=[&](){ for(int u;(u=unit++)<upto;){ if(u>0&&Clock::now()>=q.end) break;
        std::vector<double> out(32,0.0); future(q,start,q.pairs,KNOWN,u,q.seed+u*7919u,out.data()); res[u]=out; } };
    auto run=[&]{ if(q.threads<=1) work(); else { std::vector<std::thread> ts; for(int i=0;i<std::min(q.threads,upto);i++) ts.emplace_back(work); for(auto&t:ts) t.join(); } };
    const int first=(int)P[P_STAGE]; bool in[32]; std::fill(in,in+32,true);
    if(first>0&&q.samples>first){                        // a first look at every move, then only the best few
      upto=first; run(); double sum[32]={}; for(int u=0;u<first;u++) if(!res[u].empty()) for(int m=0;m<32;m++) sum[m]+=res[u][m];
      std::vector<int> id; for(int m=0;m<32;m++) if(r.alive[m]) id.push_back(m);
      std::sort(id.begin(),id.end(),[&](int a,int b){ return sum[a]>sum[b]; }); for(size_t i=(size_t)P[P_STAGEK];i<id.size();i++) in[id[i]]=false;
      start.clear(); for(auto&n:level) if(in[n.first]) start.push_back(n);
      size_t k=std::min(start.size(),keep); std::partial_sort(start.begin(),start.begin()+k,start.end(),[](const Node&a,const Node&b){return a.s>b.s;}); start.resize(k);
      unit=first; upto=q.samples; run(); }
    else run();
    for(auto&o:res) if(!o.empty()){ r.samples++; double top=0; for(int m=0;m<32;m++){ if(in[m]) r.v[m]+=o[m]; top=std::max(top,o[m]); } r.expect+=top; }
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
      int p=cols[rng()%nc],k=cols[rng()%nc]; if(known&&d<=KNOWN+FAR&&known[2*d-2]>=0){ p=known[2*d-2]; k=known[2*d-1]; }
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
    double sent(double net,double k,const Curve&left,const Curve&two,double lead,double space,double ownspace) const {
      double v=clash(net,k,left,two,space,ownspace); return net<18?std::min(v,race(left,two,lead-net*P[P_ROWCOST])):v; }   // small hits can simply be taken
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
  .06526,.09995,-.001423,-.008639,.02088,.09386,.03753,-.05879,.003784,.09356,-.1888,.0002145,.05069,-.08418,-.0704,.01227,.06142,.08732,-.05709,-.1312,
  .04735,.1269,-.02719,.1073,.1339,-.001166,.1139,.1037,-.01006,-.01878,-.007246,.1926,-.09816,-.01798,.04024,.026,-.03516,.1788,.2245,.2602,.1614,
  -.03027,.1187,-.05658,.1137,.1254,.2772,.1355,.01458,-.09838,.1935,.05024,-.01025,.1109,.2873,.03612,.1456,-.09365,-.01466,.03336,-.02803,-.3992,
  .08339,.05898,.3988,-.008721,-.0004271,.1086,.06675,.1622,-.1708,-.06255,.08176,.1266,.2014,.3433,.06287,-.1695,.141,-.07972,-.08032,.2386,.1381,
  -.2163,.05867,.03393,.001681,.02271,.1429,-.03832,.1176,.04169,-.1128,.03732,-.1082,-.3021,.1561,.1466,-.1805,-.06333,.2219,.1156,.02379,.1772,.1235,
  .1639,.1228,.1059,.04234,-.199,-.04732,.1269,-.477,.04332,.2259,-.2928,-.06458,-.01427,.08006,-.06095,-.08467,-.005807,.09739,.24,.02142,.1317,-.5143,
  -.3776,-.08835,-.4264,.03209,-.2016,.01888,-.09222,.2182,.04015,.07647,.06026,.188,.2594,.2575,.1971,.1726,-.213,-.159,-.06692,-.06841,.08953,.07473,
  -.1353,-.1733,-.0009756,-.02936,.06863,.1241,-.1873,.1145,-.05381,.03402,.02355,.1766,.03175,-.1511,.06299,.05536,.1246,.06867,.09671,-.2847,.04311,
  .1069,-.04965,.08014,.04927,-.07843,.1707,.06434,.1155,.1937,-.142,.2218,.0104,.2431,.1397,.1067,-.09547,.005186,.04887,-.04325,.2294,.2899,.2089,
  -.01675,.0313,-.3012,-.1157,-.06424,-.07562,.01233,-.03951,-.06954,.07719,.02914,-.124,-.04982,.09227,.04328,.273,.1407,.08423,.0005984,-.2011,.03908,
  .002363,-.1377,.1241,-.02919,-.1642,.07791,-.04328,-.02217,.07488,.09196,-.04829,-.1123,.1507,-.01044,.02242,.1955,.05471,-.01509,.2501,.06376,.2635,
  .237,-.05945,-.06817,-.03682,-.02199,.04947,.1549,.218,.004611,.01901,.05673,-.3135,.1418,-.05777,-.1782,.03706,.04208,-.006354,.1219,.03525,-.05112,
  -.04595,-.07518,.04583,-.05948,-.05275,-.04111,.1753,.2745,.1362,-.0007945,.1184,.003618,.1288,.2511,.05882,-.1544,-.03677,-.1561,.009338,-.1081,
  -.1578,.1089,-.1222,-.04023,.02037,-.01794,-.1244,-.1479,.09276,-.0146,.08472,-.06124,.06772,-.05846,-.03316,-.1205,.01865,.01446,-.03921,-.071,
  -.1245,.09453,-.122,.05162,-.07753,-.1105,-.002474,-.09085,.02435,.01916,-.1229,.008672,.09671,.01393,-.0288,-.06591,.04685,.1196,.1914,.1372,.09643,
  .06772,.02095,.1987,.1894,.0473,-.08649,-.04479,.07709,.1309,.2513,.2288,.1127,.1702,-.08001,-.331,-.1322,.2007,-.04319,.0535,.115,.01151,.1713,.2272,
  .167,.03699,-.001038,.2569,.2355,.006144,.2316,.08211,-.09552,-.1012,.06429,-.2381,.2161,.04962,.04723,.01573,.1878,-.0197,.05579,-.0757,-.03202,
  -.1197,-.1013,-.07103,.1785,.2939,.1986,.1108,.05182,-.06678,.08477,.0158,.1419,-.242,-.02037,-.03182,-.004925,.1296,.1857,.2075,.2184,.1339,.06952,
  .09557,.1968,.1683,.27,.2072,.4585,-.0199,.03263,.1558,.01486,-.06786,.03066,-.01465,.2662,.3281,.1181,-.1027,.2284,-.004509,-.3435,.1916,.3007,.2104,
  -.08577,.01275,.2008,-.07606,-.01768,-.1053,-.04993,.1901,.09148,-.02503,-.03168,.1504,-.1925,.4093,.1378,-.2447,.3255,-.003472,.02656,.1961,-.1323,
  -.3581,-.342,-.179,-.08528,-.2133,-.2893,-.001704,-.09619,-.2501,-.08135,.1815,-.2122,-.187,-.2672,-.03596,-.2967,.05259,.1529,-.02109,.264,.005182,
  .1045,.00317,-.3468,.09451,.1322,-.0219,.1798,-.0655,.05957,.01581,.1903,-.09881,-.09074,-.1831,-.1653,-.03496,-.1268,.03631,.1059,.2759,-.01707,
  -.1197,.1146,.04765,.2693,.2124,.02246,-.07607,-.07114,-.09677,.1352,-.07705,.1731,.02119,.05349,-.009065,.3014,.05473,.1114,.2721,.1994,.1149,.03219,
  .03074,-.06683,.1249,-.04515,.1841,.1057,.0071,.003183,.2125,.1635,-.3118,.1587,.1654,-.0173,.2384,.04686,.0281,.1001,-.003871,.1023,-.04146,.1283,
  -.07635,-.04542,.1137,.1466,.02349,.2016,.152,-.03168,.2593,.04593,.1965,.02368,-.04863,-.217,.1869,.0397,.07852,.07786,.3297,.2658,-.0061,-.09739,
  -.3049,-.01255,.01041,-.2312,.06305,.07444,-.1688,.03884,.1005,-.06467,.08498,.1909,.05662,.1797,.06385,.2567,-.1132,-.3464,.1368,-.03404,-.07457,
  .1106,.06433,-.1192,.08732,.1185,-.1301,-.08526,-.01861,.03226,-.08452,.205,.03919,.05253,.3491,.1502,.1118,.3085,.004248,.03557,.1324,.1572,-.1964,
  -.08127,.1039,.1749,.1136,.06228,.000541,.1564,.05721,-.2516,.05832,.1019,.01219,.2332,.02664,-.2949,-.1684,.2075,.04169,.02193,-.09314,.03587,.1221,
  .1621,-.07456,-.04843,.1165,.2089,-.08526,.07869,.04882,.05342,.08572,.02048,-.1279,-.06065,.1669,-.02868,.1799,.2725,.1782,.1175,.1345,-.1648,
  -.07278,.2015,-.05388,-.0221,.06294,-.1702,.1177,.07839,-.1057,.003465,.141,.02848,.1016,.1183,.1706,.06559,.1671,-.07118,-.1034,.2587,-.02996,.1387,
  .1698,.07373,-.2235,.2147,-.001467,.2655,.03452,.2413,.2611,.04071,.2597,.1201,-.1138,-.08462,.07792,.2317,-.1329,.1364,.05412,-.01548,.1228,-.06187,
  .04896,.1822,-.08895,.1865,.1449,.1998,-.2165,.1186,.02571,-.022,.2755,.3782,.2478,-.001099,-.067,.1012,-.02259,-.2341,-.1708,.05376,.04558,.03014,
  -.1568,-.4192,-.04003,-.1199,-.02015,-.09036,.1571,.412,.08832,-.4181,.3327,-.01379,-.04625,-.007696,-.09913,.1459,-.008137,.03023,.3191,.1406,
  .006507,.4758,.04984,.2088,.4498,.09566,-.167,-.281,-.008223,.0289,.1712,.1752,.07538,.1377,-.02811,-.381,-.3333,.2844,-1.795,-.07077,.2628,-.4846,
  -.09317,-.04989,.02014,-.05358,-.07834,-.2257,-.1672,.1103,-.08089,.07856,.3424,-.1491,.219,.1726,.03471,-.2874,.0516,.1273,-.03795,.1278,.02609,
  .02045,-.109,-.06735,.1313,.178,-.01865,-.1712,-.08036,.1835,-.1805,-.08252,.347,.4353,-.1949,.08043,.1502,-.005722,-.01975,.151,.02774,.08692,.2016,
  -.05262,.2433,-.01062,.06599,.05293,.2157,-.07983,.1601,-.01513,.04377,.1625,-.3115,.1199,-.2241,.04595,-.2349,-.2935,-.1906,-.5235,.1956,-.1257,
  .2217,.1514,.2191,-.05274,-.3218,-.1923,.1939,.01171,.03571,-.07851,-.004326,-.07635,-.001212,.08296,.6571,.05478,-.01938,.848,.1266,-.09988,-.2397,
  .06988,-.005616,-.08767,.003226,.03401,.1381,.09351,.2162,.05528,.05496,-.1679,.1482,.002554,-.3201,-.1043,.3195,.4489,.06919,.07817,-.02778,.0006042,
  -.1279,-.1669,-.1217,-.1045,-.08836,-.07234,.102,.2019,-.1444,.4251,.1203,-.1754,.3823,.1426,.1205,.2612,.04559,.1322,-.00637,.004832,.1263,-.1144,
  .2077,.146,.1405,-.1756,.007223,-.01738,.283,.1971,.1946,-.2244,.02874,-.1412,-.1179,.09828,.07015,.00577,-.08191,-.1047,-.2764,-.2705,-.127,.2689,
  .07834,.08705,.07934,-.2701,-.1433,.1687,.111,.1576,.1387,.02651,.1944,.3197,.09448,.2378,.17,.1035,.195,.284,-.1341,-.23,.05447,-.08265,.1055,.0796,
  .1476,.1722,.2011,.03306,-.07297,-.05295,.004896,.05302,-.1108,-.5438,.1246,.05331,.2971,.08193,.01471,-.003951,.000146,-.06228,.1664,-.07458,.03901,
  .2457,.362,-.1831,.02965,-.1867,.1547,-.04222,.0345,.3335,-.1966,.1286,.06023,.009705,.1949,-.1246,.03097,-.2785,-.1116,-.1002,.3005,.698,-.8875,
  -.4546,-.118,-.0555,.1845,-.1129,-.5571,-.4048,-.1193,-.1421,.1983,.2118,.1056,-.005652,.05285,-.1565,-.05109,.09787,.02045,-.05565,-.1085,-.1369,
  .09915,-.0382,.0386,.06257,.09555,-.01816,.1246,.108,-.07034,.08212,.3276,.2057,-.1933,.2054,-.05305,-.06145,.2068,-.03702,-.1101,-.03779,-.1786,
  -.1354,-.01402,.1782,.1257,.2466,.1663,-.2429,.1084,.01655,-.1105,-.03979,.0815,-.3672,-.1278,-.1375,-.09461,-.03062,.1417,.03714,-.08766,-.1435,
  -.08133,.002834,.2219,.07196,.04866,.4759,-.1162,.2355,.2363,.06087,-.1331,.0781,.1487,-.005263,.07321,.2613,.1163,-.0481,-.0431,-.05431,.01278,.21,
  .03593,.1189,.1396,-.1481,.02216,.1006,-.04484,-.02138,-.08492,.07477,-.09401,.2044,.06147,.01617,.2425,.08149,.07337,.2664,-.03255,.238,.1151,
  -.04815,-.05202,.1533,-.05672,.001068,.1954,.1213,.155,-.01558,-.1393,-.04976,.08578,.2222,-.2336,.00612,.07829,-.1323,.0527,.2203,.07958,.01282,
  .1767,-.07089,.2343,-.0371,-.04706,.08576,.3456,.02732,-.01759,.0529,.08748,.04954,.1505,.09897,-.02215,-.004119,.08027,-.01503,-.04506,.2858,.2107,
  .2197,.06708,.02646,-.03475,.1504,.1918,.2233,.03101,-.02942,.2092,.2343,.159,.1802,.247,-.02406,.09541,-.008042,.2401,-.1909,-.0614,.1061,-.1347,
  -.1593,.1528,-.06489,.0444,.2085,-.02977,-.1667,-.123,.004037,-.1491,-.03411,-.1383,-.09087,.04299,-.1246,-.1163,.07802,.04907,.1152,-.05259,-.08503,
  -.02002,-.004837,.1105,-.1862,-.03162,.03072,-.07366,-.09015,.09596,-.128,.03446,-.1208,.06126,-.1369,.08194,-.1739,-.04209,.1849,.2138,-.6341,
  -.03699,.2223,.03737,.08711,-.1223,.04398,-.1245,.2758,.3719,-.1792,.07159,.1172,-.1236,-.05344,-.009919,.2334,-.3008,.5264,.03174,-.9294,-.3595,
  .1609,.08646,-.5215,.04603,-.2401,.2117,-.192,-.09943,-.1269,-.0285,.1215,.1367,-.1358,-.006757,.09154,.06874,.1278,-.004326,-.1048,.1032,-.05347,
  .08075,-.03843,.0663,.1403,.145,-.1419,-.1032,-.06448,-.09943,.1497,-.01378,-.1035,-.06939,-.08614,.06363,-.136,-.1455,-.1537,.1011,.2601,.0008915,
  -.451,.1334,.111,.03782,.007093,.01883,.1755,-.1571,.2421,.4061,-.159,.1864,.2769,-.1234,-.01758,.07664,-.008993,-.1376,.6456,.1296,-1.062,-.5573,
  .2198,.1859,-.5856,-.01101,-.329,-.02786,-.1058,.1795,-.08279,.0165,.6484,.1326,-.1806,.1336,.1416,.09421,-.2423,.1866,.2633,-.4193,.1567,.2008,-.188,
  .1356,.1219,.1189,.2371,.2964,-.3823,.02933,.9367,.2359,-.1873,-.03469,.5383,.1675,.2911,.1723,.1742,-.1426,.06198,-.007819,.5484,.08077,-.02858,
  -.01757,.151,-.02328,-.1651,.1265,.2057,-.4364,.07153,.04255,-.1375,.09668,-.07426,.1263,.03273,.4171,-.7433,.05577,1.033,.4949,-.109,.04426,.5617,
  -.07478,.1785,.1715,.04927,.01765,-.1308,.02508,.09953,-.1199,-.1331,.1121,.06552,-.02879,.02573,.002841,-.1298,-.1231,.1382,-.04205,-.08209,-.01457,
  -.1032,-.04944,-.1543,.0944,.04298,-.05883,-.04604,.0496,-.0472,.01937,.04294,-.1161,.0765,.05794,.1228,-.08433,.1631,.2447,-.6248,-.006768,.2385,
  -.05874,.1009,.1719,.2335,-.08744,.2509,.2823,-.1323,.105,.1571,-.01913,.1369,-.1527,.1807,-.2977,.7575,.06693,-1.032,-.5943,.2816,.045,-.3304,-.1504,
  -.2287,-.01804,-.0433,.0581,.04174,-.1011,.5447,.2155,-.1195,.04248,.02657,.1095,.04593,.08652,.08387,-.4,.2536,.1161,.08791,.174,.1895,.1971,
  -.001995,.3094,-.6384,.1288,.8089,.4401,-.2121,-.1001,.6644,.06536,.2347,.1766,.007059,.05536,-.08589,.03231,-.0356,.1092,.1364,.1355,.007015,.09196,
  -.1558,-.09148,.02787,.0008697,-.1224,-.06903,-.07284,-.1545,.01487,.1064,.06329,-.0741,-.1432,-.1259,.002893,.1073,-.06316,-.08486,-.08319,-.0135,
  -.1481,-.1376,.1535,-.1124,-.05612,-.05879,-.1431,-.06854,.03045,-.0733,-.02372,-.000746,-.1835,.06883,.104,.08361,-.01323,.08579,-.1289,-.06888,
  -.05178,-.08477,.04245,-.04167,-.05356,-.08139,-.1464,-.05273,-.1219,.0958,.08335,.1517,-.08473,-.01617,-.01617,.1734,.1397,-.1516,.3735,-.09899,
  -.07156,.1578,.1052,.1469,.05002,.07203,.01911,-.3978,.2343,.1864,-.1176,.1918,.04548,.1484,.1793,.6252,-.861,-.06287,.9619,.4775,-.2954,.2317,.6358,
  .1915,.07834,.1037,.005848,-.01093,.06909,.02556,-.4081,.01468,.1786,.1805,.05092,-.05865,-.09499,-.05986,-.06949,.3447,-.04662,.009736,.02378,.07942,
  .1266,-.0136,.009171,-.3602,.8772,-.1714,-.9141,-.5305,.06955,.3321,-.6577,.3148,-.1235,-.004987,-.09413,-.07087,.06696,-.0216,.5439,.1661,-.07765,
  .04187,.1838,-.03107,.0697,.03334,-.02865,-.701,.1522,.05614,.02396,.2105,.05305,-.01924,.115,.4487,-1.053,-.1117,.7897,.5299,-.03055,.06131,.5386,
  .1516,.101,-.03315,-.0877,-.06399,.0542,-.2425,.4189,.1699,-.09421,.001501,.04857,.0402,-.163,.09679,.2094,-.3642,.1764,-.01157,.004614,.134,.01903,
  -.06899,.212,.5362,-.6098,.1216,.9207,.4408,-.1649,.2001,.6337,-.07273,.2072,.1401,.05145,-.0527,.05319,.01318,.4771,.06456,-.05846,.07208,.07831,
  -.1186,-.02733,.08637,.1268,-.3858,.188,-.05996,-.02454,.167,.02634,-.0563,.09805,.281,-.7864,-.07642,1.026,.5627,-.03823,.1162,.7318,.1183,.3255,
  .03197,.04035,.07387,.2568,-.1015,.1547,.1704,.1937,.09915,.2639,.1835,-.1431,-.1307,-.07235,.06377,.06676,.03424,.08971,-.005329,-.4776,-.01918,
  -.5806,.3073,.4972,.04765,-.4887,.3564,.001988,-.02597,.5487,-.7276,.7274,.427,.6651};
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
  static double judge(const Side&me,const Side&foe){ float x[2*FEATS]; feats(me,x); feats(foe,x+FEATS); return 1/(1+std::exp(net(x+FEATS,x)-net(x,x+FEATS))); }
  extern "C" void set_net(const float*w,int n){ std::copy(w,w+std::min(n,NETSIZE),NET); }
  extern "C" int net_size(){ return NETSIZE; }
  enum Plan { BUILD,MAIN,FINISH,CANCEL,PUNISH,HARASS,DESPERATE,SAVE,DOOMED };
  struct Other { Board b; int pending,busy; int pairs[6]; };         // busy = my pieces until their running chain ends
  // P_STEP = pieces a player can place while one chain link resolves (chain time / piece time)
  static int room(const Board&b){ return 6*(12-height(b.occ(),2)); }   // garbage that fills the third column



  // in: 36 cells, 6 pair colours, incoming, turns, enemies, then per other board (2 enemies + partner):
  //     exists, 36 cells, pending, busy, 6 next colours (-1 unknown); then my pieces 4-6 (-1 unknown),
  //     then all-clear bonus waiting: mine, first enemy's.
  //     With flag 32 also the line of pairs both players get, from the piece in play of whoever is behind: how many pairs
  //     the opponent is ahead of me, how many pairs are known (up to 18), the pairs.
  // opt: samples, threads, ms, seed, width, depth, flags (see decide), ms for playouts
  // out: plan, chain, garbage sent, garbage expected, chance to win by firing and by waiting (in 1/1000), my best attack
  //     within 3 pairs and in 6, theirs, was it a close call
  static thread_local double SHY=0;                       // in playouts: how much better firing must look to the other side
  struct Rec { std::vector<double> v; std::vector<int> first,depth,g; bool on=false; };   // the choices the judge looked at
  static int choose(const int*in,const int*opt,int*out,Rec*rec,bool wait_only){
    auto read=[](const int*p){ Board b; for(int c=0;c<6;c++) for(int x=0;x<6;x++) b.c[c]|=((u128)(unsigned)p[c*6+x])<<(16*x); return b; };
    Query q; q.me=read(in); std::copy(in+36,in+42,q.pairs); q.incoming=in[42]; q.turns=in[43];
    std::vector<Other> foes; Other mate{Board(),0,0,{}}; bool has_mate=false;
    for(int i=0;i<3;i++){ const int*p=in+44+i*45; if(!p[0]) continue; Other o{read(p+1),p[37],p[38],{}}; std::copy(p+39,p+45,o.pairs); if(i<2) foes.push_back(o); else { mate=o; has_mate=true; } }
    std::fill(q.ahead,q.ahead+2*FAR,-1); std::copy(in+44+3*45,in+44+3*45+6,q.ahead); int far[2*FAR]; std::fill(far,far+2*FAR,-1);
    if(opt[6]&32) std::fill(q.ahead,q.ahead+2*FAR,-1);
    if(opt[6]&32) for(int i=0;i<FAR;i++){ int a=i+KNOWN+std::max(0,-in[187]),b=i+KNOWN+std::max(0,in[187]);    // the shared line of pairs: whoever is behind gets what the other one had
      if(i<P[P_SEE]&&a<in[188]){ q.ahead[2*i]=in[189+2*a]; q.ahead[2*i+1]=in[190+2*a]; } if(i<P[P_SEEFOE]&&b<in[188]){ far[2*i]=in[189+2*b]; far[2*i+1]=in[190+2*b]; } }
    const int bonus=in[185]?ALL_CLEAR:0,foebonus=in[186]?ALL_CLEAR:0;
    q.samples=opt[0]; q.threads=opt[1]; q.end=Clock::now()+std::chrono::milliseconds(opt[2]); q.seed=(unsigned)opt[3];
    q.width=opt[4]; q.depth=std::min(opt[5],24); bool early=opt[6]&1;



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
        if(d==KNOWN-1||QUICK) m.s=evaluate(m.b)+m.bias;
        next.push_back(m);
      }
      level.swap(next); const size_t keep=20; if(QUICK&&d<KNOWN-1&&level.size()>keep){ std::nth_element(level.begin(),level.begin()+keep,level.end(),[](const Node&a,const Node&b){return a.s>b.s;}); level.resize(keep); }
    }
    auto done=[&](int m,int plan,int chain,int g,double expect){ out[0]=plan; out[1]=chain; out[2]=g; out[3]=(int)expect; return m; };
    // keep the strongest attack per first move, depth and size class
    std::sort(best.begin(),best.end(),[](const Attack&a,const Attack&b){ return a.garbage*(1-0.03*a.depth)>b.garbage*(1-0.03*b.depth); });
    if(best.size()>400){ // big ones, plus a spread of small ones
      std::vector<Attack> t(best.begin(),best.begin()+200); for(size_t i=200;i<best.size();i+=std::max<size_t>(1,(best.size()-200)/200)) t.push_back(best[i]); best.swap(t); }
    if(QUICK&&best.size()>20) best.resize(20); for(auto&a:best){ a.after=potential(a.b,2,true); a.garbage+=bonus; }
    Pot mine=potential(q.me,2,true); double keep_now=mine.score/POINTS_PER_GARBAGE;
    int total=bits(q.me.occ()), h2=height(q.me.occ(),2);



    struct Model { double answer[MAXT+1]; int room; bool busy; }; std::vector<Model> fm;
    if(early&&!(P[P_PLAY]>0&&foes.size()==1)) for(auto&f:foes){ Model m; answers(f.b,f.pairs,q.seed,q.threads,m.answer); m.room=room(f.b); m.busy=f.busy>0; fm.push_back(m); }
    // garbage that really lands on foe i if I send `net`, given the time they get to answer
    auto lands=[&](int i,double net,int chain,int depth){
      int t=std::max(0,std::min(MAXT,(int)std::ceil(depth+chain*P[P_STEP]-foes[i].busy)));
      double answer=P[P_ANSWER]*fm[i].answer[t];
      return net+foes[i].pending-answer; };



    Side me,foe; int known[2*(KNOWN+FAR)],theirs[2*(KNOWN+FAR)]; bool play=early&&P[P_PLAY]>0&&foes.size()==1;
    bool threat=!QUICK||rec; for(auto&a:best) threat|=a.garbage>=(q.incoming?1:P[P_ROLLMIN]);
    if(play&&threat){                                    // compare every attack with keeping it, on the real clock
      const Other&f=foes[0]; const int G=QUICK?1:std::max(1,std::min(12,(int)P[P_FORKS])),GW=(int)P[QUICK?P_ROLLGROW:P_FORKWIDTH]; std::copy(q.pairs,q.pairs+6,known); std::copy(q.ahead,q.ahead+2*FAR,known+6);
      std::copy(f.pairs,f.pairs+6,theirs); std::copy(far,far+2*FAR,theirs+6);
      static Curve FRESH; static std::once_flag once; std::call_once(once,[&]{ std::vector<Curve> v(12); spread(12,q.threads,[&](int i){ grow(Board(),nullptr,24,14,77+i,v[i]); }); FRESH=mix(v.data(),12); });
      std::vector<Curve> cv(2*G); spread(2*G,q.threads,[&](int i){ if(i<G) grow(q.me,known,SPAN,GW,q.seed+i*31u,cv[i]); else grow(f.b,theirs,SPAN,GW,q.seed+i*57u,cv[i],P[P_CLIMB]>0); });
      Curve M=mix(cv.data(),G),F=mix(cv.data()+G,G); for(int d=0;d<=SPAN;d++){ M.g[d]=M.g[d]*P[P_TRUST]+(M.c[d]>=1?bonus:0); F.g[d]=F.g[d]*P[P_FOE]+(F.c[d]>=1?foebonus:0); }
      Duel du; du.fresh=FRESH; du.myroom=room(q.me); du.foeroom=room(f.b);
      double in=q.incoming,busy=f.busy,due=std::max(0,q.turns)+1;      // my last piece before it lands is number `due`
      // chance to win if I send g with a chain of c links at piece s, keeping a board that grows like `left`
      auto fire=[&](double g,double c,double s,const Curve&left,double own){
        double e=s+c*P[P_STEP],net=g-in; if(net<0) return -net<6?std::min(0.5,du.race(left,F,e-busy-net*P[P_ROWCOST])):1-Duel::hit(-net,own);
        return du.sent(net+f.pending,e-busy,left,F,e-busy,du.foeroom,own); };
      auto keepv=[](const Attack&a){ return a.after.score-300*a.depth+(a.b.occ()?0:20000); };
      std::vector<std::pair<double,int>> o; std::vector<int> pickd;
      for(size_t i=0;i<best.size();i++){ auto&a=best[i]; if(in>0&&a.depth+1>due) continue; if(!(P[P_EMPTY]>0&&!a.b.occ())&&(a.garbage<1||(in<=0&&a.garbage<P[P_MINHIT]))) continue;      // P_EMPTY: value of an all clear
        o.push_back({fire(a.garbage,a.chain,a.depth+1,FRESH,room(a.b))-P[P_DELAY]*a.depth,(int)i}); }
      std::sort(o.begin(),o.end(),[](auto&a,auto&b){ return a.first>b.first; });
      for(size_t i=0;i<o.size()&&i<(QUICK?1u:5u);i++) pickd.push_back(o[i].second);
      std::sort(o.begin(),o.end(),[&](auto&a,auto&b){ return keepv(best[a.second])>keepv(best[b.second]); });
      for(size_t i=0;i<o.size()&&pickd.size()<(QUICK?2u:10u);i++) if(std::find(pickd.begin(),pickd.end(),o[i].second)==pickd.end()) pickd.push_back(o[i].second);
      const size_t n=pickd.size(); std::vector<Curve> lefts(n);
      spread((int)n,q.threads,[&](int i){ auto&a=best[pickd[i]]; Curve l; int rest[2*(KNOWN+FAR)]; std::fill(rest,rest+2*(KNOWN+FAR),-1); std::copy(known+2*(a.depth+1),known+2*(KNOWN+FAR),rest);
        grow(a.b,rest,20,QUICK?(int)P[P_ROLLGROW]:8,q.seed+i*91u,l); for(int d=0;d<=SPAN;d++) l.g[d]=l.g[d]*P[P_TRUST]+(l.c[d]>=1&&!a.b.occ()?ALL_CLEAR:0); lefts[i]=l; });
      auto junk=[](const Board&b){ return (double)bits(b.c[5]); };
      me.c=M; me.in=in; me.at=in>0?due:0; me.busy=1; me.room=room(q.me); me.cells=bits(q.me.occ()); me.junk=junk(q.me);
      foe.c=F; foe.in=f.pending; foe.at=f.pending?1:0; foe.busy=busy; foe.room=room(f.b); foe.cells=bits(f.b.occ()); foe.junk=junk(f.b);
      std::vector<double> v(n+1); v[n]=judge(me,foe);
      spread((int)n,q.threads,[&](int i){ auto&a=best[pickd[i]]; Side m=me,o=foe; double e=a.depth+1+a.chain*P[P_STEP],sent=a.garbage-in;
        m.c=lefts[i]; m.in=std::max(0.0,-sent); m.at=m.in>0?std::max(e,due):0; m.busy=e; m.room=room(a.b); m.cells=bits(a.b.occ()); m.junk=junk(a.b);
        if(sent>0){ o.in+=sent; o.at=e; }
        v[i]=judge(m,o); if(!a.b.occ()&&in<=0&&P[P_EMPTY]>0){ double x=std::exp(P[P_EMPTY]); v[i]=v[i]*x/(1-v[i]+v[i]*x); } });      // better odds: the judge never saw an all clear in training
      size_t none=n,pick=none; auto gain=[&](size_t i){ return v[i]-P[P_DELAY2]*best[pickd[i]].depth; };      // none: build on
      for(size_t i=0;i<n;i++) if(gain(i)>(pick==none?v[none]+P[P_EDGE3]+(in>0?0:SHY):gain(pick))) pick=i;
      if(rec){ rec->on=true; rec->v=v; for(int p:pickd){ rec->first.push_back(best[p].first); rec->depth.push_back(best[p].depth); rec->g.push_back(best[p].garbage); } }
      if(wait_only) pick=none;
      out[4]=(int)(1000*(pick<n?v[pick]:0)); out[5]=(int)(1000*v[none]); out[6]=(int)M.at(3); out[7]=(int)M.at(6); out[8]=(int)F.at(3); out[9]=(int)F.at(6);
      if(pick<n){ auto&a=best[pickd[pick]]; return done(a.first,in>0?CANCEL:a.garbage<30?HARASS:v[pick]>0.8?FINISH:MAIN,a.chain,a.garbage,0); }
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
    Build r; if(QUICK&&P[P_ROLLBUILD]<1){ std::fill(r.v,r.v+32,-1e18); std::fill(r.alive,r.alive+32,false); double low=1e18; for(auto&n:level) low=std::min(low,n.s); for(auto&n:level){ r.alive[n.first]=true; r.v[n.first]=std::max(r.v[n.first],n.s-low+1); } }
    else r=build(q,level);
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



  // ---------------------------------------------------------------- playouts
  // At a close call every option is played out many times by two quick copies of this bot, with the same random pieces for
  // each option. Time is counted in pieces. A playout stops once enough moves were made and nothing is in the air.
  struct Pend { int g; double land; };
  struct Seat { Board b; int n=0,know=0,known[12]; double t=0,busy=0; std::vector<Pend> in; bool alive=true,clear=false;
    int waiting() const { int s=0; for(auto&p:in) s+=p.g; return s; } };
  static unsigned mixh(unsigned a,unsigned b){ uint64_t z=((uint64_t)a<<32|b)+0x9E3779B97F4A7C15ULL; z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return (unsigned)(z^(z>>31)); }
  struct Table { Seat p[2]; int col[4]; unsigned seq; int shared=0,off[2]={0,0},line[36];      // shared: length of the known part of the line both players draw from
    void piece(int who,int i,int*o) const { const Seat&s=p[who]; if(shared){ int j=i+off[who]; if(j<shared){ o[0]=line[2*j]; o[1]=line[2*j+1]; return; } if(i<s.know){ o[0]=s.known[2*i]; o[1]=s.known[2*i+1]; return; } i=j; unsigned h=mixh(seq,i); o[0]=col[h&3]; o[1]=col[h>>2&3]; return; } if(i<s.know){ o[0]=s.known[2*i]; o[1]=s.known[2*i+1]; return; } unsigned h=mixh(seq+who*(p[0].know!=p[1].know),i); o[0]=col[h&3]; o[1]=col[h>>2&3]; } };
  static int seat_think(const Table&g,int who,unsigned seed,Rec*rec,int threads=0){      // threads: search fully, build only
    const Seat&m=g.p[who],&f=g.p[1-who]; int in[187]; std::fill(in,in+187,0);
    auto cells=[](const Board&b,int*o){ for(int c=0;c<6;c++) for(int x=0;x<6;x++) o[c*6+x]=(int)((unsigned)(b.c[c]>>(16*x))&0xFFFF); };
    cells(m.b,in); for(int i=0;i<3;i++) g.piece(who,m.n+i,in+36+2*i); double land=1e9; for(auto&p:m.in) land=std::min(land,p.land); in[42]=m.waiting(); in[43]=in[42]?std::max(0,(int)(land-m.t)):0;
    int*o=in+44; o[0]=1; cells(f.b,o+1); o[37]=f.waiting(); o[38]=std::max(0,(int)std::ceil(f.busy-m.t)); for(int i=0;i<3;i++) g.piece(1-who,f.n+i,o+39+2*i);
    std::fill(in+179,in+185,-1); in[185]=m.clear; in[186]=f.clear; int out[10],opt[7]={1,1,99999,(int)(seed>>1),24,8,1}; if(threads){ opt[0]=2; opt[1]=threads; opt[4]=60; opt[5]=12; } SHY=who?P[P_SHY]:0; int mv=choose(in,opt,out,rec,threads>0); SHY=0; return mv; }
  static void seat_move(Table&g,int who,int mv,unsigned salt){
    Seat&p=g.p[who],&f=g.p[1-who]; int pr[2]; g.piece(who,p.n,pr); int sc=0,ch=place(p.b,pr[0],pr[1],mv%8,mv/8,&sc,true); p.n++; p.t+=1; if(ch<0){ p.alive=false; return; }
    if(ch){ if(p.clear){ sc+=ALL_CLEAR*POINTS_PER_GARBAGE; p.clear=false; } if(!p.b.occ()) p.clear=true; int s=sc/POINTS_PER_GARBAGE; p.busy=p.t+=ch*P[P_STEP];
      while(s&&!p.in.empty()){ int u=std::min(p.in[0].g,s); s-=u; p.in[0].g-=u; if(!p.in[0].g) p.in.erase(p.in.begin()); } if(s) f.in.push_back({s,p.t}); }
    int due=0; for(auto&q:p.in) if(q.land<=p.t) due+=q.g;
    if(due){ std::vector<Pend> k; for(auto&q:p.in) if(q.land>p.t) k.push_back(q); int left=drop_garbage(p.b,due,mixh(salt,p.n)); if(left) k.insert(k.begin(),{left,p.t}); p.in=k; p.t+=0.67; if(dead(p.b)) p.alive=false; } }
  static double playout(Table g,int first,unsigned seed){          // my chance to win after the move `first`
    seat_move(g,0,first,seed);
    for(int c=1;g.p[0].alive&&g.p[1].alive;c++){ int w=g.p[0].t<=g.p[1].t?0:1; const Seat&u=g.p[w],&o=g.p[1-w]; if(c>120) return .5;
      bool quiet=c>=P[P_ROLLCUT]&&u.in.empty()&&o.in.empty()&&o.busy<=u.t; Rec r; int mv=seat_think(g,w,mixh(seed,c),quiet?&r:nullptr);
      if(quiet&&r.on){ double v=*std::max_element(r.v.begin(),r.v.end()); return w?1-v:v; } seat_move(g,w,mv,seed); }
    return g.p[0].alive?1:0; }
  static std::atomic<bool> HALT{false};
  extern "C" void halt(int on){ HALT=on; }                                      // stops playouts early: the next piece is here
  // opt[6] adds up: 1 = attacks allowed, 2 = no playouts now, 4 = my third pair is not known yet, 8 = build only,
  // 16 = the other side still places a piece before I do, 32 = in[] ends with the shared line of pairs
  extern "C" int decide(const int*in,const int*opt,int*out){
    int guess[225]; const bool hidden=opt[6]&4; if(opt[6]&8){ out[10]=0; return choose(in,opt,out,nullptr,true); }
    if(hidden){ std::copy(in,in+(opt[6]&32?225:187),guess); unsigned h=mixh((unsigned)opt[3],3); for(int i=0;i<2;i++) guess[40+i]=in[36+(h>>8*i)%4]; in=guess; }     // stand-in for the pair nobody has seen
    const bool can=P[P_ROLLS]>0&&(opt[6]&1)&&in[44]&&!in[44+45]&&!in[44+90]; Rec rec; out[10]=0;      // 1v1 only
    int mv=choose(in,opt,out,can?&rec:nullptr,false); if(!can||!rec.on||rec.first.empty()) return mv;
    double wait=rec.v.back(); std::vector<int> ix; for(size_t i=0;i<rec.first.size();i++) if(rec.depth[i]==0) ix.push_back((int)i);
    if(ix.empty()) return mv;
    std::sort(ix.begin(),ix.end(),[&](int a,int b){ return rec.v[a]>rec.v[b]; }); double top=rec.v[ix[0]];
    if(std::fabs(top-wait)>=P[P_CLOSE]||std::max(top,wait)<.03||std::min(top,wait)>.97) return mv;
    out[10]=1; if(opt[6]&2) return mv;                                       // a close call, but playouts were not wanted now
    const auto end=Clock::now()+std::chrono::milliseconds(opt[7]);
    struct Option { int mv; double v; int out[10]; double sum=0; bool on=true; }; std::vector<Option> o;
    auto add=[&](int m,double v,const int*u){ for(auto&e:o) if(e.mv==m) return; Option e; e.mv=m; e.v=v; std::copy(u,u+10,e.out); o.push_back(e); };
    auto attack=[&](int i){ int u[10]; std::copy(out,out+10,u); u[0]=in[42]>0?CANCEL:rec.g[i]<30?HARASS:MAIN; u[1]=2; u[2]=rec.g[i]; u[3]=0; add(rec.first[i],rec.v[i],u); };
    if(out[0]==BUILD) add(mv,wait,out); else { int u[10]; std::copy(out,out+10,u); add(mv,std::max(top,wait),u); int w=choose(in,opt,u,nullptr,true); add(w,wait,u); }
    for(size_t i=0;i<ix.size()&&i<2;i++) attack(ix[i]);
    for(int i:ix) if(rec.g[i]>=100&&rec.v[i]>wait-P[P_CLOSE]){ attack(i); break; }
    if(o.size()<2) return mv;
    Table g; auto read=[](const int*p){ Board b; for(int c=0;c<6;c++) for(int x=0;x<6;x++) b.c[c]|=((u128)(unsigned)p[c*6+x])<<(16*x); return b; };
    Seat&a=g.p[0],&f=g.p[1]; a.b=read(in); f.b=read(in+45); std::copy(in+36,in+42,a.known); a.know=hidden?2:3; for(int i=0;i<3&&!hidden&&in[179+2*i]>=0;i++){ a.known[6+2*i]=in[179+2*i]; a.known[7+2*i]=in[180+2*i]; a.know++; }
    std::copy(in+83,in+89,f.known); while(f.know<3&&f.known[2*f.know]>=0) f.know++;
    if((opt[6]&32)&&P[P_ONELINE]>0&&std::abs(in[187])<=FAR){ g.shared=in[188]; g.off[0]=std::max(0,-in[187]); g.off[1]=std::max(0,in[187]); std::copy(in+189,in+189+2*std::min(18,in[188]),g.line); }
    a.clear=in[185]; f.clear=in[186]; if(in[42]) a.in.push_back({in[42],in[43]+.5}); f.t=in[82]>0?in[82]-.5:opt[6]&16?-.5:.5; f.busy=in[82]>0?f.t:0; if(in[81]) f.in.push_back({in[81],0});
    bool used[5]={}; int nc=0; for(int c=0;c<5;c++){ used[c]=a.b.c[c]||f.b.c[c]; for(int i=0;i<6;i++) used[c]|=a.known[i]==c; if(used[c]&&nc<4) g.col[nc++]=c; } for(int c=0;c<5&&nc<4;c++) if(!used[c]) g.col[nc++]=c;
    if((opt[6]&16)&&!in[82]&&P[P_GUESS]>0) seat_move(g,1,seat_think(g,1,opt[3],nullptr,std::max(1,opt[1])),opt[3]);      // the answer is only used if they just build on
    const int R=(int)P[P_ROLLS],B=8; int done=0;
    auto stop=[&]{ return HALT||Clock::now()>end; };
    while(done<R&&!stop()){                                                      // in batches; options that fall behind are dropped
      int n=(int)o.size(),b=std::min(B,R-done); std::vector<double> r(n*b,0);
      spread(n*b,std::max(1,opt[1]),[&](int j){ int i=j%n,k=done+j/n; if(!o[i].on||stop()) return; bool was=QUICK; QUICK=true; Table t=g; t.seq=mixh((unsigned)opt[3],k); r[j]=playout(t,o[i].mv,t.seq^77u); QUICK=was; });
      if(stop()) break;                                                          // an unfinished batch does not count
      for(int j=0;j<n*b;j++) o[j%n].sum+=r[j];
      done+=b; double best=0; for(auto&e:o) if(e.on) best=std::max(best,e.sum);
      int left=0; for(auto&e:o){ if(e.sum<best-(2+.12*done)) e.on=false; left+=e.on; } if(left<2) break; }
    if(!done){ out[10]=0; return mv; }
    int pick=-1; double pv=-1; for(size_t i=0;i<o.size();i++) if(o[i].on){ double v=(o[i].sum+P[P_ROLLW]*o[i].v)/(done+P[P_ROLLW])-(o[i].out[0]==BUILD?0:P[P_TAX]); if(v>pv){ pv=v; pick=(int)i; } }
    for(auto&e:o) if(e.on) e.out[e.out[0]==BUILD?5:4]=(int)(1000*e.sum/done);         // report what the playouts say
    std::copy(o[pick].out,o[pick].out+10,out); return o[pick].mv;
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
