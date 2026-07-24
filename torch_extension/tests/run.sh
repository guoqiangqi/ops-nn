source /opt/gjw/cann/ascend-toolkit/set_env.sh && conda activate gjw_ 
cd /opt/gjw/ops-nn/torch_extension && python3 -m pytest tests/test_situ_glu.py -v