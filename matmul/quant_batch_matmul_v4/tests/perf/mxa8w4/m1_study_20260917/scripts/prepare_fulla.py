from pathlib import Path
r=Path(__file__).parent/'gemv_fulla';p=r/'src/block_mmad_weight_prologue_mx.h';s=p.read_text()
s=s.replace('        hasBias_ = params.hasBias;','''        hasBias_ = params.hasBias;
        // Reuse only the A storage already reserved in the first L1 half.
        // Converted B and both scale windows retain their original addresses.
        aHalfCapacity_ = (l1BufferNum_ / 2U) * l1BaseM * Align64(kL1Size_);''')
s=s.replace('        gemvK_ = (CanSplitNForK256()', '        // Load2D reads whole 512B units even for a short final K step.\n        // Reserve one extra unit inside the existing A allocation.\n        fullA_ = gemv_ && kSize_ + 512U <= aHalfCapacity_;\n        gemvK_ = (CanSplitNForK256()')
s=s.replace('            auto tensorAL1 = l1Storage_.MakeATensor(l1BufIdx, mL1Len_, kL1LenAligned);','''            fullAKOffset_ = fullA_ ? kL1Offset : 0U;
            auto tensorAL1 = l1Storage_.MakeATensor(fullA_ ? 0U : l1BufIdx, mL1Len_, kL1LenAligned);''')
s=s.replace('const auto& l1DataSlot = bufferManager_.GetL1ASlot(l1BufIdx);','const auto& l1DataSlot = bufferManager_.GetL1ASlot(fullA_ ? 0U : l1BufIdx);')
s=s.replace('''            {
                auto l1DataLock = l1DataSlot.LockMte2();
                CopyAGmToL1(tensorA, tensorAL1, kL1Offset, kL1Len);
                ClearConvertedWeightL1Tail(tensorBL1, kL1Len);
            }''','''            if (fullA_) {
                // A is the same vector for all N tiles on this core. The
                // persistent MTE1 lease keeps it live until kernel completion.
                if (!fullALoaded_) {
                    auto l1DataLock = l1DataSlot.LockMte2();
                    CopyAGmToL1(tensorA, tensorAL1, 0U, kSize_);
                    fullALoaded_ = true;
                }
            } else {
                auto l1DataLock = l1DataSlot.LockMte2();
                CopyAGmToL1(tensorA, tensorAL1, kL1Offset, kL1Len);
                ClearConvertedWeightL1Tail(tensorBL1, kL1Len);
            }''')
s=s.replace('tensorAL1.data().get() + kL0Offset,','tensorAL1.data().get() + fullAKOffset_ + kL0Offset,')
s=s.replace('    uint64_t gemvK_{0};','''    uint64_t gemvK_{0};
    uint64_t aHalfCapacity_{0};
    uint64_t fullAKOffset_{0};
    bool fullA_{false};
    bool fullALoaded_{false};''')
p.write_text(s);next((r/'package').glob('**/blaze/gemm/block/'+p.name)).write_text(s)
f=r/'rebuild.py';f.write_text(f.read_text().replace('/home/s00940320/mxa8w4_gemv_20260917/gemv_general',str(r)))
