// best-known tour: 2-opt + or-opt local search with random kicks. stdin: n seconds, then points. stdout: tour
#include <bits/stdc++.h>
using namespace std; int n; vector<vector<double>> d; typedef vector<int> T;
double len(const T&t){double s=0;for(int i=0;i<n;i++)s+=d[t[i]][t[(i+1)%n]];return s;}
void ls(T&t){bool g=true;while(g){g=false;
 for(int i=0;i<n-1;i++)for(int j=i+2;j<n;j++){if(i==0&&j==n-1)continue;int a=t[i],b=t[i+1],c=t[j],e=t[(j+1)%n];
  if(d[a][c]+d[b][e]<d[a][b]+d[c][e]-1e-9){reverse(t.begin()+i+1,t.begin()+j+1);g=true;}}
 for(int L=1;L<=3;L++)for(int i=0;i<n;i++){rotate(t.begin(),t.begin()+1,t.end());int p=t[n-1],a=t[0],b=t[L-1],q=t[L];double r=d[p][a]+d[b][q]-d[p][q];
  int bj=-1;bool rv=false;double best=1e-9;for(int j=L;j<n-1;j++){int x=t[j],y=t[j+1];double u=r-(d[x][a]+d[b][y]-d[x][y]),v=r-(d[x][b]+d[a][y]-d[x][y]);if(u>best){best=u;bj=j;rv=false;}if(v>best){best=v;bj=j;rv=true;}}
  if(bj>=0){if(rv)reverse(t.begin(),t.begin()+L);rotate(t.begin(),t.begin()+L,t.begin()+bj+1);g=true;}}}}
int main(){double sec;cin>>n>>sec;vector<double>x(n),y(n);for(int i=0;i<n;i++)cin>>x[i]>>y[i];d.assign(n,vector<double>(n));for(int i=0;i<n;i++)for(int j=0;j<n;j++)d[i][j]=hypot(x[i]-x[j],y[i]-y[j]);
 mt19937 r(1);T t(n);iota(t.begin(),t.end(),0);ls(t);double b=len(t);auto t0=chrono::steady_clock::now();
 while(chrono::duration<double>(chrono::steady_clock::now()-t0).count()<sec){T u=t;rotate(u.begin(),u.begin()+r()%n,u.end());int w=min(n-1,50);int c[3];do{for(int&k:c)k=1+r()%w;sort(c,c+3);}while(c[0]==c[1]||c[1]==c[2]);
  rotate(u.begin()+c[0],u.begin()+c[1],u.begin()+c[2]);ls(u);double l=len(u);if(l<b-1e-9){b=l;t=u;}}
 for(int v:t)cout<<v+1<<' ';}
