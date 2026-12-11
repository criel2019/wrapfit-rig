// SPDX-License-Identifier: LGPL-2.1-or-later
// Client distributed with complete corresponding source, including LGPL headers.
// Baran & Popovic, "Automatic Rigging and Animation of 3D Characters", 2007.
#include "pinocchio/pinocchioApi.h"
#include "pinocchio/debugging.h"
#include <fstream>
#include <iomanip>
#include <memory>
#include <chrono>
#include <limits>
#include <future>
#include <thread>
#include <atomic>
#include <cstdlib>
#include "anatomical_branches.h"

class NamedSkeleton : public Skeleton {
public:
    vector<string> names;
    NamedSkeleton(const NamedSkeleton &source, const vector<Vector3> &positions) {
        names=source.names;
        for(size_t i=0;i<names.size();++i) {
            const int parent=source.fPrev()[i];
            makeJoint(names[i],positions[i],parent<0 ? string() : names[parent]);
            const int opposite=source.fSym()[i];
            if(opposite>=0 && opposite<int(i)) makeSymmetric(names[i],names[opposite]);
        }
        initCompressed();
        for(size_t i=0;i<source.cfMap().size();++i) {
            const string &name=names[source.cfMap()[i]];
            if(source.cFeet()[i]) setFoot(name);
            if(source.cFat()[i]) setFat(name);
        }
    }
    NamedSkeleton(const string &filename) {
        ifstream input(filename.c_str());
        string name, parent, symmetry; double x,y,z; int foot,fat;
        vector<string> feet, fats;
        while(input >> name >> parent >> x >> y >> z >> symmetry >> foot >> fat) {
            makeJoint(name, Vector3(x,y,z), parent == "-" ? string() : parent);
            names.push_back(name);
            if(symmetry != "-") makeSymmetric(name,symmetry);
            if(foot) feet.push_back(name);
            if(fat) fats.push_back(name);
        }
        if(names.empty()) throw runtime_error("Empty named skeleton");
        initCompressed();
        for(const auto &name : feet) setFoot(name);
        for(const auto &name : fats) setFat(name);
    }
};

// Optional raw geometry receipt for independently reviewed source compilation.
// The graph indices and heuristic regions below do not certify anatomy or
// correspondence to an original surface part. Default embedding is unchanged.
static void writeMedialGraphDiagnostic(const Mesh &mesh, const PtGraph &graph,
                                      const vector<Sphere> &spheres,
                                      const AnatomicalBranches &anatomy) {
    const char *path=std::getenv("MOTIONROOM_RIG_MEDIAL_GRAPH_JSON");
    if(!path || !*path) return;
    if(graph.verts.size()!=spheres.size() || anatomy.region.size()!=spheres.size())
        throw runtime_error("Inconsistent medial graph diagnostic indices");
    ofstream out(path);
    if(!out) throw runtime_error("Cannot create requested medial graph diagnostic");
    out << setprecision(17)
        << "{\"schema\":\"packed_medial_graph/v1\",\"diagnostic_only\":true"
        << ",\"coordinate_system\":\"input_off_xyz\",\"original_surface_part_correspondence\":false"
        << ",\"normalization\":{\"scale\":" << mesh.scale << ",\"to_add\":["
        << mesh.toAdd[0] << ',' << mesh.toAdd[1] << ',' << mesh.toAdd[2]
        << "],\"inverse_applied\":true},\"centers\":[";
    for(size_t i=0;i<graph.verts.size();++i) {
        const Vector3 p=(graph.verts[i]-mesh.toAdd)/mesh.scale;
        if(i) out << ',';
        out << '[' << p[0] << ',' << p[1] << ',' << p[2] << ']';
    }
    out << "],\"radii\":[";
    for(size_t i=0;i<spheres.size();++i) {
        if(i) out << ',';
        out << spheres[i].radius/mesh.scale;
    }
    out << "],\"edges\":[";
    bool first=true;
    for(size_t a=0;a<graph.edges.size();++a) for(int b:graph.edges[a]) if(int(a)<b) {
        if(!first) out << ',';
        first=false; out << '[' << a << ',' << b << ']';
    }
    const auto indices=[&](const vector<int> &values) {
        out << '[';
        for(size_t i=0;i<values.size();++i) { if(i) out << ','; out << values[i]; }
        out << ']';
    };
    out << "],\"regions\":"; indices(anatomy.region);
    out << ",\"region_method\":\"heuristic_torso_rooted_clearance_geodesics\""
        << ",\"root\":" << anatomy.root << ",\"chest\":" << anatomy.chest
        << ",\"pelvis\":" << anatomy.pelvis << ",\"tips\":[";
    for(int i=0;i<5;++i) { if(i) out << ','; out << anatomy.tips[i]; }
    out << "],\"paths\":[";
    for(size_t i=0;i<anatomy.paths.size();++i) { if(i) out << ','; indices(anatomy.paths[i]); }
    out << "],\"head_terminal\":" << anatomy.tips[0] << ",\"head_path\":";
    if(anatomy.paths.size()>1) indices(anatomy.paths[1]); else out << "[]";
    out << ",\"source_rig_used\":false}\n";
    if(!out) throw runtime_error("Cannot finish requested medial graph diagnostic");
}

int main(int argc, char **argv) {
    try {
        if(argc == 2 && string(argv[1]) == "--human-template") {
            HumanSkeleton skeleton;
            const vector<string> joints={"shoulders","back","hips","head",
                "lthigh","lknee","lankle","lfoot","rthigh","rknee","rankle","rfoot",
                "lshoulder","lelbow","lhand","rshoulder","relbow","rhand"};
            Mesh templateDomain;
            for(const auto &name : joints) {
                const int index=skeleton.getJointForName(name);
                if(index < 0) throw runtime_error("Public human template joint missing");
                MeshVertex vertex;
                vertex.pos=skeleton.fGraph().verts[index];
                templateDomain.vertices.push_back(vertex);
            }
            // Use the library's exact unit-cube normalization, without
            // duplicating its margin or any anatomical proportions here.
            templateDomain.normalizeBoundingBox();
            cout << setprecision(17) << '{';
            for(size_t i=0;i<joints.size();++i) {
                const int index=skeleton.getJointForName(joints[i]);
                if(index < 0) throw runtime_error("Public human template joint missing");
                const Vector3 &p=templateDomain.vertices[i].pos;
                if(i) cout << ',';
                cout << '"' << joints[i] << "\":[" << p[0] << ',' << p[1] << ',' << p[2] << ']';
            }
            cout << "}\n";
            return 0;
        }
        if(argc < 4) throw runtime_error("mesh.off output.json template.tsv [template.tsv ...]");
        Debugging::setOutStream(cerr);
        auto start=chrono::steady_clock::now();
        Mesh input(argv[1]);
        Mesh mesh=prepareMesh(input);
        if(mesh.vertices.empty()) throw runtime_error("Prepared mesh is empty or disconnected");
        unique_ptr<TreeType> field(constructDistanceField(mesh));
        vector<Sphere> medial=sampleMedialSurface(field.get());
        vector<Sphere> spheres=packSpheres(medial);
        PtGraph graph=connectSamples(field.get(),spheres);
        const AnatomicalBranches anatomy=identifyAnatomicalBranches(graph,spheres);
        writeMedialGraphDiagnostic(mesh,graph,spheres,anatomy);
        vector<Vector3> centres;
        for(const auto &s : medial) centres.push_back(s.center);
        double sharedSeconds=chrono::duration<double>(chrono::steady_clock::now()-start).count();
        double bestPenalty=numeric_limits<double>::infinity();
        vector<Vector3> best; vector<string> names; int selected=-1;
        struct Match {
            shared_ptr<NamedSkeleton> skeleton;
            double penalty=numeric_limits<double>::infinity();
            vector<int> discrete;
        };
        vector<Match> matches(argc-3);
        atomic<size_t> next(0);
        // Searches only read shared geometry and own their search state. Bound
        // concurrency because each priority queue can be large; leave a CPU
        // available for the editor. Candidate set and selection order are fixed.
        unsigned hardware=thread::hardware_concurrency();
        size_t workers=min(matches.size(),size_t(min(4u,hardware>1?hardware-1:1u)));
        vector<future<void>> tasks;
        for(size_t w=0;w<workers;++w) {
            tasks.push_back(async(launch::async,[&] {
                for(size_t i=next.fetch_add(1);i<matches.size();i=next.fetch_add(1)) {
                    auto &match=matches[i];
                    match.skeleton=make_shared<NamedSkeleton>(argv[i+3]);
                    auto possible=computePossibilities(graph,spheres,*match.skeleton);
                    for(size_t joint=0;joint<possible.size();++joint) {
                        const string &name=match.skeleton->names[match.skeleton->cfMap()[joint]];
                        auto &nodes=possible[joint];
                        nodes.erase(remove_if(nodes.begin(),nodes.end(),[&](int node) {
                            return !anatomicalCandidate(anatomy,graph,spheres,name,node);
                        }),nodes.end());
                    }
                    match.discrete=discreteEmbed(graph,spheres,*match.skeleton,possible,&match.penalty);
                }
            }));
        }
        for(auto &task:tasks) task.get();
        vector<double> penalties;
        for(size_t i=0;i<matches.size();++i) {
            const auto &match=matches[i];
            penalties.push_back(match.penalty);
            if(!match.discrete.empty() && match.penalty < bestPenalty) {
                bestPenalty=match.penalty; selected=int(i);
            }
        }
        // Refinement does not affect the discrete score. Refine only the chosen
        // candidate, rather than each temporary incumbent.
        if(selected>=0) {
            const auto &match=matches[selected];
            auto initial=splitPaths(match.discrete,graph,*match.skeleton);
            if(anatomy.continuedPalm[0]>=0 || anatomy.continuedPalm[1]>=0) {
                // The public refinement penalizes deviation from template
                // directions. For a measured bent branch, use the embedded
                // path's directions rather than forcing it back to an A/T pose.
                NamedSkeleton posed(*match.skeleton,initial);
                best=refineEmbedding(field.get(),centres,initial,posed);
            } else best=refineEmbedding(field.get(),centres,initial,*match.skeleton);
            names=match.skeleton->names;
        }
        if(best.empty()) throw runtime_error("No globally valid skeleton embedding for any template");
        ofstream output(argv[2]);
        if(!output) throw runtime_error("Cannot create result");
        output << setprecision(17) << "{\"engine\":\"public_pinocchio_global_embedding\",\"points\":{";
        for(size_t i=0;i<best.size();++i) {
            Vector3 p=(best[i]-mesh.toAdd)/mesh.scale;
            if(i) output << ',';
            output << '"' << names[i] << "\":[" << p[0] << ',' << p[1] << ',' << p[2] << ']';
        }
        output << "},\"selected_template\":" << selected << ",\"penalty\":" << bestPenalty;
        output << ",\"template_penalties\":[";
        for(size_t i=0;i<penalties.size();++i) {
            if(i) output << ',';
            if(isfinite(penalties[i])) output << penalties[i]; else output << "null";
        }
        output << "],\"medial_samples\":" << medial.size() << ",\"packed_spheres\":" << spheres.size();
        output << ",\"anatomical_domains\":{\"method\":\"torso_rooted_clearance_geodesics\",\"root\":" << anatomy.root;
        output << ",\"chest\":" << anatomy.chest << ",\"pelvis\":" << anatomy.pelvis << ",\"region_counts\":[";
        for(int region=0;region<6;++region) {
            if(region) output << ',';
            output << count(anatomy.region.begin(),anatomy.region.end(),region);
        }
        output << "],\"source_rig_used\":false}";
        output << ",\"shared_geometry_seconds\":" << sharedSeconds;
        output << ",\"total_seconds\":" << chrono::duration<double>(chrono::steady_clock::now()-start).count() << "}\n";
        return 0;
    } catch(const exception &error) { cerr << "Embedding failed: " << error.what() << endl; return 2; }
}
