from pathlib import Path
r=Path('/home/s00940320/mxa8w4_gemv_20260917/gemv')
src=Path('/home/s00940320/ops-tensor/include/blaze/gemm/block/block_mmad_weight_prologue_mx.h')
s=src.read_text()
s=s.replace('        kTileCount_ = CeilDiv(kSize_, kL1Size_);','''        kTileCount_ = CeilDiv(kSize_, kL1Size_);
        // Experimental MX GEMV: keep complete K256 stages and the validated
        // N128/N256 consumers. L1 allocation stays unchanged (ample pad space).
        gemv_ = !IsTrans<LayoutA>::value && !hasBias_ && mL1Len_ == 1U &&
                kSize_ % 256U == 0U && kL1Size_ == 256U && kL0Size_ == 128U &&
                scaleKL1Size_ % 256U == 0U && (nL1Len_ == 256U || nL1Len_ <= 128U);''')
s=s.replace('    bool hasBias_{false};','    bool hasBias_{false};\n    bool gemv_{false};')
s=s.replace('        asc::te::copy(copyGM2L1, tensorAL1, gmBlockA);','''        if (gemv_) {
            asc_set_gm2l1_loop_size(1U, 1U);
            asc_copy_gm2l1_align((__cbuf__ int8_t*)tensorAL1.data().get(),
                (__gm__ int8_t*)gmBlockA.data().get(), 1U, kL1Len, 0U, 0U, false, 0U, 0U, 0U);
            return;
        }
        asc::te::copy(copyGM2L1, tensorAL1, gmBlockA);''')
s=s.replace('        asc::te::copy(copyScaleGM2L1, tensorScaleAL1, gmBlockScaleA);','''        if (gemv_) {
            asc_set_gm2l1_loop_size(1U, 1U);
            asc_copy_gm2l1_align((__cbuf__ int8_t*)tensorScaleAL1.data().get(),
                (__gm__ int8_t*)gmBlockScaleA.data().get(), scaleWindowCols / 8U, 8U,
                0U, 24U, false, 0U, 8U, 32U);
        } else {
            asc::te::copy(copyScaleGM2L1, tensorScaleAL1, gmBlockScaleA);
        }''')
s=s.replace('        auto copyL12L0A = asc::te::make_copy(asc::te::copy_l1_to_l0a{});','''        if (gemv_) {
            // GEMV consumes a contiguous K vector, not a padded M16 NZ matrix.
            asc_copy_l12l0a((__ca__ AType*)tensorAL0.data().get(),
                (__cbuf__ AType*)tensorAL1.data().get() + kL0Offset,
                0U, 0U, 1U, CeilDiv(realL0K, 512UL), 1U, 1U);
            return;
        }
        auto copyL12L0A = asc::te::make_copy(asc::te::copy_l1_to_l0a{});''')
s=s.replace('''            asc::te::copy(asc::te::make_copy(asc::te::copy_l1_to_l0scalea{}), scaleAL0,
                tensorScaleAL1.slice(asc::te::make_coord(uint64_t{0}, scaleKOffset),
                    asc::te::make_shape(mL1Len_, SCALE_COLS)));''','''            if (gemv_) {
                asc_copy_l12l0a_mx(aSlot.Addr() >> 4,
                    (__cbuf__ ScaleAType*)tensorScaleAL1.data().get() + scaleKOffset * 4U,
                    0U, 0U, 1U, 1U, 1U, 0U);
            } else {
                asc::te::copy(asc::te::make_copy(asc::te::copy_l1_to_l0scalea{}), scaleAL0,
                    tensorScaleAL1.slice(asc::te::make_coord(uint64_t{0}, scaleKOffset),
                        asc::te::make_shape(mL1Len_, SCALE_COLS)));
            }''')
s=s.replace('        asc::te::copy(copyScaleA, tensorScaleAL0, tensorBlockScaleAL1);','''        if (gemv_) {
            uint8_t steps = CeilDiv(realL0K, 1024UL);
            asc_copy_l12l0a_mx(l0Offset >> 4,
                (__cbuf__ ScaleAType*)tensorScaleAL1.data().get() + scaleKOffset * 4U,
                0U, 0U, 1U, steps, steps, 0U);
        } else {
            asc::te::copy(copyScaleA, tensorScaleAL0, tensorBlockScaleAL1);
        }''')
s=s.replace('            asc::te::mmad(atom, cFragment, tensorAL0, tensorBL0);','''            if (gemv_) {
                auto gemvAtom = asc::te::make_mmad(asc::te::mmad_operation{}, GemvTraitMX{}).with(params);
                asc::te::mmad(gemvAtom, cFragment, tensorAL0, tensorBL0);
            } else {
                asc::te::mmad(atom, cFragment, tensorAL0, tensorBL0);
            }''')
s=s.replace('''        } else {
            asc::te::mmad(mmadAtom, tensorL0C, tensorAL0, tensorBL0);
        }''','''        } else if (gemv_) {
            auto gemvAtom = asc::te::make_mmad(asc::te::mmad_operation{}, GemvTraitMX{}).with(mmadParams);
            asc::te::mmad(gemvAtom, tensorL0C, tensorAL0, tensorBL0);
        } else {
            asc::te::mmad(mmadAtom, tensorL0C, tensorAL0, tensorBL0);
        }''')
s=s.replace('private:\n    class L1Storage', '''private:
    struct GemvTraitMX {
        using TraitType = asc::te::mmad_trait;
        static constexpr TraitType value{0, false, false, false, asc::te::mmad_type::mx};
    };

    class L1Storage''')
(r/'src'/src.name).write_text(s)
headers=list((r/'package').glob('**/blaze/gemm/block/'+src.name));assert len(headers)==1,headers
headers[0].write_text(s)
f=r/'rebuild.py';f.write_text(f.read_text().replace('/home/s00940320/mxa8w4_search_fix_20260917/kernel_final',str(r)))
print(headers[0])
