source /opt/gjw/cann/ascend-toolkit/set_env.sh && conda activate gjw_ 

export op_name=situ_glu,situ_glu_grad
rm -rf build && bash build.sh --pkg --soc=ascend910b --vendor_name=custom --ops=${op_name}
rm -rf build && bash build.sh --pkg --soc=ascend950--vendor_name=custom --ops=${op_name}

python3 -m build --wheel -n
python3 -m pip install dist/cann_ops_nn-1.0.0-*.whl --no-deps --force-reinstall 

cd ./torch_extension && python3 -m pytest tests/test_situ_glu.py -v
cd ./torch_extension && python3 -m pytest tests/test_situ_glu_grad.py -v
cd ./torch_extension && python3 -m pytest tests/test_situ_glu_network.py -v
cd ./torch_extension && python3 -m pytest tests/test_situ_glu_grad_network.py -v
cd ./torch_extension && python3 -m pytest tests/test_situ_glu_graph_mode.py -v