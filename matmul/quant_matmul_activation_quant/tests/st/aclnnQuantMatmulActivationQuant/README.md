Commands that generate atk cases:
atk case \
  -f case_quant_matmul_activation_quant.yaml \
  -p generate_quant_matmul_activation_quant.py

Commands that run all atk cases:
atk task \
  -n node.yaml \
  -p executor_aclnnQuantMatmulActivationQuant.py \
  -c result/case_quant_matmul_activation_quant/json/all_case_quant_matmul_activation_quant.json