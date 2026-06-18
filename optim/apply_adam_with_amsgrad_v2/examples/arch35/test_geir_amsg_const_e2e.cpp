#include <iostream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include <ctime>

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"
#include "nn_training_ops.h"

#define FAILED -1
#define SUCCESS 0
using namespace ge;

std::string GetTime() { time_t t; time(&t); char b[64]; strftime(b,sizeof(b),"%H:%M:%S",localtime(&t)); return b; }

static op::Data MakeData(const std::string& name, int idx, const std::vector<int64_t>& shape, float value,
                         std::vector<Tensor>& feeds, std::vector<float>& store) {
    int64_t size=1; for(auto d:shape) size*=d; store.assign(size,value);
    TensorDesc desc(ge::Shape(shape), FORMAT_ND, DT_FLOAT); desc.SetPlacement(ge::kPlacementHost);
    auto d=op::Data(name); d.set_attr_index(idx); d.update_input_desc_x(desc); d.update_output_desc_y(desc);
    Tensor t(desc, reinterpret_cast<uint8_t*>(store.data()), size*sizeof(float)); feeds.push_back(t); return d;
}
static op::Const MakeConst(const std::string& name, float v, std::vector<float>& store){
    store.assign(1,v); TensorDesc desc(ge::Shape({1}),FORMAT_ND,DT_FLOAT);
    Tensor t(desc, reinterpret_cast<uint8_t*>(store.data()), sizeof(float));
    auto c=op::Const(name); c.set_attr_value(t); c.update_output_desc_y(desc); return c;
}

int main() {
    Graph graph("apply_adam_with_amsgrad_v2_graph");
    std::map<AscendString,AscendString> g={{"ge.exec.deviceId","0"},{"ge.graphRunMode","1"}};
    if(ge::GEInitialize(g)!=SUCCESS){printf("init fail\n");return FAILED;}
    std::vector<int64_t> sp={8};
    std::vector<float> svar,sm,sv,svh,sg,b1p,b2p,lr,b1,b2,eps; std::vector<Tensor> in;
    auto var=MakeData("var",0,sp,1.0f,in,svar); auto m=MakeData("m",1,sp,0.5f,in,sm);
    auto vv=MakeData("v",2,sp,0.25f,in,sv); auto vhat=MakeData("vhat",3,sp,0.2f,in,svh);
    auto grad=MakeData("grad",4,sp,0.1f,in,sg);
    auto cb1p=MakeConst("b1p",0.9f,b1p); auto cb2p=MakeConst("b2p",0.99f,b2p);
    auto clr=MakeConst("lr",0.01f,lr); auto cb1=MakeConst("b1",0.9f,b1);
    auto cb2=MakeConst("b2",0.999f,b2); auto ceps=MakeConst("eps",1e-8f,eps);
    auto op1=op::ApplyAdamWithAmsgradV2("ams1");
    op1.set_input_var(var).set_input_m(m).set_input_v(vv).set_input_vhat(vhat)
       .set_input_beta1_power(cb1p).set_input_beta2_power(cb2p).set_input_lr(clr)
       .set_input_beta1(cb1).set_input_beta2(cb2).set_input_epsilon(ceps).set_input_grad(grad)
       .set_attr_use_locking(false);
    std::vector<Operator> inputs={var,m,vv,vhat,grad};
    std::vector<Operator> outputs={op1};
    graph.SetInputs(inputs).SetOutputs(outputs);
    std::map<AscendString,AscendString> bo; Session* s=new Session(bo);
    uint32_t gid=0; std::map<AscendString,AscendString> go;
    if(s->AddGraph(gid,graph,go)!=SUCCESS){printf("%s AddGraph failed\n",GetTime().c_str());delete s;GEFinalize();return FAILED;}
    std::vector<Tensor> out;
    if(s->RunGraph(gid,in,out)!=SUCCESS){printf("%s RunGraph failed\n",GetTime().c_str());delete s;GEFinalize();return FAILED;}
    printf("%s RunGraph success, outputs=%zu\n",GetTime().c_str(),out.size());
    delete s; GEFinalize(); return SUCCESS;
}
