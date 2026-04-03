#include <queue>
#include <map>
#include <iostream>

using namespace std;

struct adaptBlock {
    int nums;
    int adaptM;
    int adaptN;
};

int ConvCeilDiv(int a, int b) {
    return (a + b - 1) / b;
}

int alignB(int a, int b) {
    return ((a + b - 1) / b) * b;
}

int minAdaptBaseM = 256;
int minAdaptBaseN = 256;
int coreNums = 80;

void dfs(vector<adaptBlock> &adaptBlocks, int adaptBaseM, int adaptBaseN) {
    if (!adaptBaseM || !adaptBaseN) return;
    int curCoreNums = 0;
    for (auto &adaptBlock: adaptBlocks) {
        curCoreNums += adaptBlock.nums * ConvCeilDiv(adaptBlock.adaptM, adaptBaseM) *
                       ConvCeilDiv(adaptBlock.adaptN, adaptBaseN);
    }
    if (curCoreNums <= coreNums && adaptBaseM * adaptBaseN < minAdaptBaseM * minAdaptBaseN) {
        minAdaptBaseM = adaptBaseM;
        minAdaptBaseN = adaptBaseN;
    }
    if (curCoreNums < coreNums) {
        dfs(adaptBlocks, adaptBaseM - 16, adaptBaseN);
        dfs(adaptBlocks, adaptBaseM, adaptBaseN - 16);
    }
}

void genAdaptBlocks(vector<adaptBlock> &adaptBlocks, int batch, int oriN, int oriM, int baseM, int baseN, int mWindow) {
    int mCuts = ConvCeilDiv(oriM, baseM);
    int nCuts = ConvCeilDiv(oriN, baseN);
    int tailBaseM = oriM % baseM;
    if (!tailBaseM) tailBaseM = baseM;
    int tailBaseN = oriN % baseN;
    if (!tailBaseN) tailBaseN = baseN;

    int allCuts = mCuts * nCuts * batch;
    int allStandardCuts = (allCuts / coreNums) * coreNums;
    if (allStandardCuts == allCuts) return;

    int mWindowsAllCuts = mWindow * nCuts * batch;
    int tailMWindowsCuts = allStandardCuts % mWindowsAllCuts;
    int tailMCuts = tailMWindowsCuts % mCuts;

    if (tailMCuts) {
        int adaptOriM1 = tailMCuts * baseM;
        if ((allStandardCuts / mWindowsAllCuts) * mWindow + tailMCuts == mCuts) {
            adaptOriM1 = adaptOriM1 - baseM + tailBaseM;
        }
        int adaptNCuts = batch * nCuts - ConvCeilDiv(tailMWindowsCuts, mCuts);
        int tailBatch = adaptNCuts / nCuts;
        int tailNCuts = adaptNCuts % nCuts;
        adaptBlocks[0] = {tailBatch, adaptOriM1, oriN};
        if (tailNCuts) adaptBlocks[1] = {1, adaptOriM1, tailNCuts * baseN};
    }

    if (tailMWindowsCuts) {
        int adaptOriM2 = (mWindow - tailMCuts) * baseM;
        if ((allStandardCuts / mWindowsAllCuts) * mWindow + mWindow == mCuts) {
            adaptOriM2 = adaptOriM2 - baseM + tailBaseM;
        }
        int adaptNCuts = batch * nCuts - tailMWindowsCuts / mCuts;
        int tailBatch = adaptNCuts / nCuts;
        int tailNCuts = adaptNCuts % nCuts;
        adaptBlocks[2] = {tailBatch, adaptOriM2, oriN};
        if (tailNCuts) adaptBlocks[3] = {1, adaptOriM2, tailNCuts * baseN};
    }

    int adaptOriM3 = (mCuts - ConvCeilDiv(allStandardCuts, mWindowsAllCuts) * mWindow) * baseM;
    if (!adaptOriM3) return;
    adaptOriM3 = adaptOriM3 - baseM + tailBaseM;
    adaptBlocks[4] = {batch, adaptOriM3, oriN};
}

void genAdaptInfo(vector<adaptBlock> &adaptBlocks, vector<int> &allCutsLevels, vector<int> &adaptOriMsLevels,
                  vector<int> &adaptOriNsLevels, vector<int> &adaptTailBatchTailBaseNLevels) {
    for (int j = 0; j < 2; j++) {
        for (int i = 0; i < 2; i++) {
            allCutsLevels[j] += adaptBlocks[j * 2 + i].nums *
                                ConvCeilDiv(adaptBlocks[j * 2 + i].adaptM, minAdaptBaseM) *
                                ConvCeilDiv(adaptBlocks[j * 2 + i].adaptN, minAdaptBaseN);
        }
        adaptOriMsLevels[j] = max(adaptBlocks[j * 2].adaptM, adaptBlocks[j * 2 + 1].adaptM);
        adaptOriNsLevels[j] = max(adaptBlocks[j * 2].adaptN, adaptBlocks[j * 2 + 1].adaptN);
        adaptTailBatchTailBaseNLevels[j] = adaptBlocks[j * 2 + 1].adaptN % minAdaptBaseN;
        if (!adaptTailBatchTailBaseNLevels[j]) adaptTailBatchTailBaseNLevels[j] = minAdaptBaseN;
    }
    allCutsLevels[2] += adaptBlocks[4].nums *
                        ConvCeilDiv(adaptBlocks[4].adaptM, minAdaptBaseM) *
                        ConvCeilDiv(adaptBlocks[4].adaptN, minAdaptBaseN);
    adaptOriMsLevels[2] = adaptBlocks[4].adaptM;
    adaptOriNsLevels[2] = adaptBlocks[4].adaptN;
}

int main() {
    vector<adaptBlock> adaptBlocks(5, {0, 0, 0});
    genAdaptBlocks(adaptBlocks, 9, 1536, 1024, 256, 256, 4);
    dfs(adaptBlocks, 256, 256);
    vector<int> allCutsLevels(3, 0);
    vector<int> adaptOriMsLevels(3, 0);
    vector<int> adaptOriNsLevels(3, 0);
    vector<int> adaptTailBatchTailBaseNLevels(2, 0);
    cout << minAdaptBaseM << " " << minAdaptBaseN << endl;
    genAdaptInfo(adaptBlocks, allCutsLevels, adaptOriMsLevels, adaptOriNsLevels, adaptTailBatchTailBaseNLevels);
    for (int i = 0; i < 3; i++) {
        cout << allCutsLevels[i] << " " << adaptOriMsLevels[i] << " " << adaptOriNsLevels[i] << endl;
    }
    for (int i = 0; i < 2; i++) {
        cout << adaptTailBatchTailBaseNLevels[i] << endl;
    }
}