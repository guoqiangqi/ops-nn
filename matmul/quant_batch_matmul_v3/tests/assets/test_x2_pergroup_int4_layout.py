"""CPU address/layout model for the 1952 packed B path; this is not a device test.

Build independent ND -> NZ64 storage, model packed DMA strips and s4 transpose
padding overwrites, then compare every live L0B element with the original ND.
Hardware LoadData layout and MMAD numerical correctness still need MC62 ST.
"""
import unittest


def align(value, unit):
    return (value + unit - 1) // unit * unit


def nz_index(row, col, rows, c0=64):
    return (col // c0) * align(rows, 16) * c0 + row * c0 + col % c0


def set_int4(buf, index, value):
    shift=4*(index % 2)
    buf[index//2]=(buf[index//2] & ~(15 << shift)) | ((value & 15) << shift)


def get_int4(buf, index):
    value=(buf[index//2] >> (4*(index % 2))) & 15
    return value if value < 8 else value-16


class PackedBLayoutTest(unittest.TestCase):
    def check_case(self, n, k, trans, base_n, base_k, batch):
        rows,cols=(n,k) if trans else (k,n)
        matrix_bytes=align(rows,16)*align(cols,64)//2
        gm=bytearray(matrix_bytes*(batch+1))
        def weight(kk,nn):
            return ((kk*7+nn*3+batch*5) % 16)-8
        for kk in range(k):
            for nn in range(n):
                r,c=(nn,kk) if trans else (kk,nn)
                set_int4(gm,batch*matrix_bytes*2+nz_index(r,c,rows),weight(kk,nn))
        for n_start in range(0,n,base_n):
            actual_n=min(base_n,n-n_start)
            for k_start in range(0,k,base_k):
                actual_k=min(base_k,k-k_start)
                self.assertEqual(actual_k % 64,0)
                # Exercise the second physical L1 half and byte -> nibble conversion.
                b_offset=524288+48*base_k
                l1=bytearray(b_offset+base_n*base_k//2)
                if trans:
                    count=align(actual_k,64)//64
                    length=align(actual_n,16)*32
                    src_gap=(align(n,16)-align(actual_n,16))*32
                    src_start=batch*matrix_bytes+(k_start//64)*align(n,16)*32+n_start*32
                else:
                    count=align(actual_n,64)//64
                    length=align(actual_k,16)*32
                    src_gap=(align(k,16)-align(actual_k,16))*32
                    src_start=batch*matrix_bytes+(n_start//64)*align(k,16)*32+k_start*32
                for strip in range(count):
                    source=src_start+strip*(length+src_gap)
                    destination=b_offset+strip*length
                    self.assertLessEqual(source+length,len(gm))
                    self.assertLessEqual(destination+length,len(l1))
                    l1[destination:destination+length]=gm[source:source+length]
                l0=bytearray(base_n*base_k//2)
                if trans:
                    for nn in range(actual_n):
                        for kk in range(actual_k):
                            source=2*b_offset+nz_index(nn,kk,actual_n)
                            destination=(kk//64)*actual_n*64+nn*64+kk%64
                            set_int4(l0,destination,get_int4(l1,source))
                else:
                    # Each K64 step writes a full padded N64 strip, but its live stride
                    # is actual_n. Subsequent steps overwrite the preceding padding.
                    for chunk in range(actual_k//64):
                        for nn in range(align(actual_n,64)):
                            for q in range(64):
                                kk=chunk*64+q
                                source=2*b_offset+nz_index(kk,nn,actual_k)
                                destination=chunk*actual_n*64+nn*64+q
                                self.assertLess(destination,2*len(l0))
                                set_int4(l0,destination,get_int4(l1,source))
                for kk in range(actual_k):
                    for nn in range(actual_n):
                        destination=(kk//64)*actual_n*64+nn*64+kk%64
                        self.assertEqual(get_int4(l0,destination),weight(k_start+kk,n_start+nn))

    def test_signed_nibbles(self):
        buf=bytearray(8)
        for i,value in enumerate(range(-8,8)):
            set_int4(buf,i,value)
        self.assertEqual([get_int4(buf,i) for i in range(16)],list(range(-8,8)))

    def test_packed_copy_and_transpose(self):
        for trans in (False,True):
            for n,k,base_n,base_k,batch in [
                (32,128,64,128,0),(96,640,64,128,1),
                (256,1152,128,192,2),(384,512,256,128,0),
            ]:
                with self.subTest(n=n,k=k,trans=trans,batch=batch):
                    self.check_case(n,k,trans,base_n,base_k,batch)


    def test_k64_padding_with_b_poison_and_both_m_halves(self):
        # Independent physical NZ oracle: A's ND2NZ unit is K32, but s8s4 reads K64.
        # Start L1 dirty and poison all padded B values, so missing A32 clear is visible.
        for base_m, actual_m in ((32, 16), (64, 48), (256, 256)):
            half_m = base_m // 2
            for valid_k in (1, 17, 33, 63, 65, 129, 257):
                padded_k = align(valid_k, 64)
                nd_k = align(valid_k, 32)
                storage = [93] * (align(actual_m, 16) * padded_k)
                def a_value(row, kk):
                    return (row * 11 + kk * 5) % 17 - 8
                for row in range(actual_m):
                    for kk in range(nd_k):
                        storage[nz_index(row, kk, actual_m, 32)] = a_value(row, kk) if kk < valid_k else 0
                clear_start = align(actual_m, 16) * nd_k
                clear_end = align(actual_m, 16) * padded_k
                storage[clear_start:clear_end] = [0] * (clear_end - clear_start)
                b_values = [(kk * 3) % 16 - 8 for kk in range(valid_k)] + [7] * (padded_k - valid_k)
                for half in range((actual_m + half_m - 1) // half_m):
                    for local_row in range(min(half_m, actual_m - half * half_m)):
                        row = half * half_m + local_row
                        physical_dot = sum(storage[nz_index(row, kk, actual_m, 32)] * b_values[kk]
                                           for kk in range(padded_k))
                        logical_dot = sum(a_value(row, kk) * b_values[kk] for kk in range(valid_k))
                        self.assertEqual(physical_dot, logical_dot)


if __name__=='__main__':
    unittest.main()
