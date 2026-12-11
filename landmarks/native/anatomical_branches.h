// SPDX-License-Identifier: LGPL-2.1-or-later
// Torso-rooted domains for a canonical, upright humanoid medial graph.
// Geometry: Baran & Popovic (SIGGRAPH 2007), sampled interior spheres.
// Path principle: Sato et al., TEASAR (Pacific Graphics 2000), rooted geodesics.
// The anatomical branch classification below is an independent implementation;
// it is not the voxel TEASAR algorithm or a learned semantic segmentation.
#pragma once
#include <queue>
#include <limits>
#include <algorithm>
#include <cmath>

struct AnatomicalBranches {
    int root=-1, chest=-1, pelvis=-1;
    int tips[5]={-1,-1,-1,-1,-1}; // head, left/right hand, left/right foot
    int continuedPalm[2]={-1,-1};
    double midline=0;
    vector<int> region;
    vector<vector<int>> paths;
};

struct AnatomicalDistances {
    vector<double> distance;
    vector<int> parent;
};

inline AnatomicalDistances anatomicalDistances(const PtGraph &g, const vector<Sphere> &s,
                                               const vector<int> &seeds) {
    const double inf=std::numeric_limits<double>::infinity();
    AnatomicalDistances result{vector<double>(g.verts.size(),inf),vector<int>(g.verts.size(),-1)};
    using Entry=std::pair<double,int>;
    std::priority_queue<Entry,vector<Entry>,std::greater<Entry>> queue;
    for(int i:seeds) { result.distance[i]=0; queue.emplace(0,i); }
    while(!queue.empty()) {
        const auto current=queue.top(); queue.pop();
        const int a=current.second;
        if(current.first!=result.distance[a]) continue;
        for(int b:g.edges[a]) {
            // Arc length divided by measured local clearance; dimensionless.
            const double radius=(s[a].radius+s[b].radius)/2;
            if(!(radius>0)) throw runtime_error("Nonpositive medial clearance");
            const double next=current.first+(g.verts[a]-g.verts[b]).length()/radius;
            if(next<result.distance[b]) {
                result.distance[b]=next; result.parent[b]=a; queue.emplace(next,b);
            }
        }
    }
    return result;
}

inline vector<int> anatomicalPath(const AnatomicalDistances &d,int a,int b) {
    vector<int> path{b};
    while(path.back()!=a) {
        const int previous=d.parent[path.back()];
        if(previous<0 || path.size()>d.parent.size()) throw runtime_error("Disconnected anatomical branch");
        path.push_back(previous);
    }
    std::reverse(path.begin(),path.end()); return path;
}

inline AnatomicalBranches identifyAnatomicalBranches(const PtGraph &g,const vector<Sphere> &s) {
    AnatomicalBranches out;
    const int count=int(g.verts.size());
    if(count==0 || s.size()!=g.verts.size()) throw runtime_error("Invalid medial graph");
    double volume=0;
    for(int i=0;i<count;++i) {
        const double w=std::pow(s[i].radius,3); volume+=w; out.midline+=w*g.verts[i][0];
    }
    if(!(volume>0)) throw runtime_error("Empty medial volume");
    out.midline/=volume;
    vector<bool> central(count);
    for(int i=0;i<count;++i) central[i]=std::abs(g.verts[i][0]-out.midline)<=s[i].radius;
    auto lateral=[&](int root,int i) {
        const auto d=g.verts[i]-g.verts[root];
        return std::abs(d[0])>=std::abs(d[1]) && std::abs(d[0])>=std::abs(d[2]);
    };
    auto farthest=[&](const AnatomicalDistances &d,int root,int sign,bool arm) {
        int best=-1;
        for(int i=0;i<count;++i) {
            const auto delta=g.verts[i]-g.verts[root];
            const bool direction=arm ? lateral(root,i) : delta[1]<0 && std::abs(delta[1])>=std::abs(delta[0]);
            if(!direction || !std::isfinite(d.distance[i])) continue;
            int origin=i;
            if(!arm) {
                // Name a leg where it leaves the pelvis, not at the foot.
                // A foot can cross the midline while belonging to the same leg.
                origin=-1;
                for(int node:anatomicalPath(d,root,i)) if(!central[node]) { origin=node; break; }
                if(origin<0 || g.verts[origin][1]>=g.verts[root][1]) continue;
            }
            if((g.verts[origin][0]-out.midline)*sign>0 &&
               (best<0 || d.distance[i]>d.distance[best])) best=i;
        }
        return best;
    };
    double bestSpan=-1;
    for(int candidate=0;candidate<count;++candidate) {
        if(!central[candidate]) continue;
        bool maximum=true;
        for(int neighbour:g.edges[candidate])
            if(central[neighbour] && s[neighbour].radius>s[candidate].radius) maximum=false;
        if(!maximum) continue;
        const auto d=anatomicalDistances(g,s,{candidate});
        const int left=farthest(d,candidate,1,true), right=farthest(d,candidate,-1,true);
        if(left<0 || right<0) continue;
        // A central sphere may lie in the crotch or one proximal leg. Both
        // arms remain reachable there, so arm span alone is insufficient.
        // Require both downward leg outlets before selecting the trunk root.
        if(farthest(d,candidate,1,false)<0 || farthest(d,candidate,-1,false)<0) continue;
        const auto path=anatomicalPath(anatomicalDistances(g,s,{left}),left,right);
        const int crossing=*std::min_element(path.begin(),path.end(),[&](int a,int b) {
            return std::abs(g.verts[a][0]-out.midline)<std::abs(g.verts[b][0]-out.midline);
        });
        if(g.verts[crossing][1]<g.verts[candidate][1]) continue;
        const double span=std::abs(g.verts[left][0]-g.verts[right][0]);
        if(span>bestSpan || (span==bestSpan && g.verts[candidate][1]<g.verts[out.root][1])) {
            bestSpan=span; out.root=candidate;
        }
    }
    if(out.root<0) throw runtime_error("No torso with two lateral branches");
    const auto rooted=anatomicalDistances(g,s,{out.root});
    out.tips[1]=farthest(rooted,out.root,1,true); out.tips[2]=farthest(rooted,out.root,-1,true);
    out.tips[3]=farthest(rooted,out.root,1,false); out.tips[4]=farthest(rooted,out.root,-1,false);
    for(int i=0;i<count;++i)
        if(central[i] && std::isfinite(rooted.distance[i]) &&
           (out.tips[0]<0 || g.verts[i][1]>g.verts[out.tips[0]][1])) out.tips[0]=i;
    for(int tip:out.tips) if(tip<0) throw runtime_error("Unresolved torso branch");
    const auto arms=anatomicalPath(anatomicalDistances(g,s,{out.tips[2]}),out.tips[2],out.tips[1]);
    out.chest=*std::min_element(arms.begin(),arms.end(),[&](int a,int b) {
        return std::abs(g.verts[a][0]-out.midline)<std::abs(g.verts[b][0]-out.midline);
    });
    const auto leftLeg=anatomicalPath(rooted,out.root,out.tips[3]);
    const auto rightLeg=anatomicalPath(rooted,out.root,out.tips[4]);
    size_t common=0;
    while(common<std::min(leftLeg.size(),rightLeg.size()) && leftLeg[common]==rightLeg[common]) ++common;
    out.pelvis=leftLeg[common-1];
    if(g.verts[out.pelvis][1]>=g.verts[out.chest][1]) throw runtime_error("No resolved trunk above leg fork");
    out.paths.push_back(anatomicalPath(anatomicalDistances(g,s,{out.chest}),out.chest,out.pelvis));
    const auto chestPaths=anatomicalDistances(g,s,{out.chest});
    for(int k=0;k<5;++k) {
        vector<int> path;
        if(k>=3) {
            const auto &leg=k==3 ? leftLeg : rightLeg;
            for(auto it=leg.begin()+common;it!=leg.end();++it)
                path.push_back(*it);
        } else {
            const auto full=anatomicalPath(chestPaths,out.chest,out.tips[k]);
            for(int i:full)
                if(k==0 ? g.verts[i][1]>g.verts[out.chest][1] : !central[i]) path.push_back(i);
        }
        if(path.empty()) throw runtime_error("Empty anatomical branch domain");
        out.paths.push_back(path);
    }
    vector<AnatomicalDistances> domains;
    for(const auto &path:out.paths) domains.push_back(anatomicalDistances(g,s,path));
    out.region.resize(count);
    for(int i=0;i<count;++i) {
        int best=0;
        for(int k=1;k<6;++k) if(domains[k].distance[i]<domains[best].distance[i]) best=k;
        out.region[i]=best;
    }
    // The lateral direction identifies the arm outlet only. Continue within
    // its rooted domain when an elbow bends out of that initial direction.
    // The other trunk/head/leg domains prevent hair or a nearby leg becoming
    // an arm merely because it has a distant surface endpoint.
    bool continued=false;
    for(int arm=0;arm<2;++arm) {
        const int region=arm+2, previous=out.tips[arm+1];
        int terminal=previous;
        for(int i=0;i<count;++i)
            if(out.region[i]==region && chestPaths.distance[i]>chestPaths.distance[terminal]) terminal=i;
        continued=continued || terminal!=previous;
        out.tips[arm+1]=terminal;
        auto path=anatomicalPath(chestPaths,out.chest,terminal);
        // The first medial radius maximum proximal to the distal branch is
        // its palm volume; the subsequent contraction is the wrist region.
        int palm=terminal;
        for(int j=int(path.size())-2;j>=0 && out.region[path[j]]==region;--j) {
            if(s[path[j]].radius<s[palm].radius) break;
            palm=path[j];
        }
        out.continuedPalm[arm]=palm;
        out.paths[region].clear();
        for(int i:path) if(!central[i]) out.paths[region].push_back(i);
    }
    if(!continued) out.continuedPalm[0]=out.continuedPalm[1]=-1;
    return out;
}

inline bool anatomicalCandidate(const AnatomicalBranches &a,const PtGraph &g,
                                 const vector<Sphere> &s,const string &name,int i) {
    if(name=="chest" || name=="pelvis") {
        const int joint=name=="chest" ? a.chest : a.pelvis;
        return (g.verts[i]-g.verts[joint]).length()<=s[i].radius+s[joint].radius;
    }
    if(name=="head") return a.region[i]==1;
    const bool left=name.find("Left_")==0, right=name.find("Right_")==0;
    if(!left && !right) return true;
    const bool leg=name.find("hip")!=string::npos || name.find("knee")!=string::npos ||
                   name.find("ankle")!=string::npos || name.find("toe")!=string::npos;
    if(!leg && (g.verts[i][0]-a.midline)*(left?1:-1)<=0) return false;
    if(name.find("palm")!=string::npos && a.continuedPalm[left?0:1]>=0) {
        const int palm=a.continuedPalm[left?0:1];
        return a.region[i]==(left?2:3) &&
               (g.verts[i]-g.verts[palm]).length()<=s[i].radius+s[palm].radius;
    }
    if(name.find("toe")!=string::npos) {
        const int tip=a.tips[left?3:4];
        // The terminal foot sphere is found after tracing out from the torso.
        // Overlapping terminal spheres describe a measured foot domain; the
        // global fit must not shorten a whole leg by putting its toe at a knee.
        return (g.verts[i]-g.verts[tip]).length()<=s[i].radius+s[tip].radius;
    }
    return a.region[i]==(leg ? (left?4:5) : (left?2:3));
}
