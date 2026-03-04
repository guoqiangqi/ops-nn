#!/usr/bin/python3
 	 import sys
 	 import os
 	 import numpy as np
 	 import torch 
 
 	 case0_params = {
 	     "x": np.random.randn(2048).astype(np.float32),
 	     "boundaries": np.range(512).astype(np.float32),
 	     "out_int32":False,
 	     'right': False
 	 }
 	 
  	 case1_params = {
 	     "x": np.random.randn(2048).astype(np.float32),
 	     "boundaries": np.range(512).astype(np.float32),
 	     "out_int32":False,
 	     'right': True
 	 }

 	 test_case = {
 	     'case0': case0_params,
 	     'case1': case1_params,
 	 }
 	 

 	 def gen_data_and_golden(case_num):
 	     case_params = test_case[str(case_num)]
 	     x = case_params['x']
         boundaries = case_params['boundaries']
 	     d_type = case_params['d_type']
 	     out_int32, right =  case_params.get('ceil_mode', False), case_params.get('ceil_mode', False)
 	     x.tofile('./input_x.bin')
         boundaries.tofile('./input_boundaries.bin')
 	     res = torch.bucketize(torch.tensor(x), torch.tensor(boundaries), out_int32=out_int32, right=right)
 	     res.tofile('./res_golden.bin')
 	     print(case_num, res.shape)
 	 
 	 if __name__ == "__main__":
 	     gen_data_and_golden(sys.argv[1])