#include <bits/stdc++.h>
using namespace std;

// グローバル変数（事前にセットされていると仮定）
int N;
vector<pair<int,int>> p2rc;
vector<pair<int,int>> p2direc;


// 戻り値をまとめる構造体
struct PikanResult {
    int ref_count;   // 参照した数
    int del_count;   // 削除した数
    set<pair<int,int>> route_record;   // 通過した座標
    set<pair<int,int>> delete_record;  // 壊した座標
};

// hq に入れる要素を格納する構造体
struct HqEntry {
    int neg_ref_count;
    int neg_del_count;
    int ppp;
    set<pair<int,int>> ref_record;
};

// single_pikan 関数
PikanResult single_pikan(int ppp, vector<vector<int>>& mda) {
    PikanResult result;
    result.ref_count = 0;
    result.del_count = 0;

    // 初期位置と方向
    int cur_r = p2rc[ppp].first;
    int cur_c = p2rc[ppp].second;
    pair<int,int> cur_direc = p2direc[ppp];

    while (true) {
        int mval = mda[cur_r][cur_c];

        if (mval != 0) {
            result.route_record.insert({cur_r, cur_c});
            result.ref_count++;

            // 耐久値デクリメント
            int sign = (mval > 0) ? 1 : -1;
            int new_abs = abs(mval) - 1;

            if (new_abs == 0) {
                mda[cur_r][cur_c] = 0;
                result.delete_record.insert({cur_r, cur_c});
                result.del_count++;
            } else {
                mda[cur_r][cur_c] = sign * new_abs;
            }

            // 鏡による方向変化
            cur_direc = {cur_direc.second * sign, cur_direc.first * sign};
        }

        // 次の位置へ
        int next_r = cur_r + cur_direc.first;
        int next_c = cur_c + cur_direc.second;

        if (next_r < 0 || next_r >= N || next_c < 0 || next_c >= N) {
            return result;
        }

        cur_r = next_r;
        cur_c = next_c;
    }
}

// Python の first_all_pikan_noheap 相当
vector<HqEntry> first_all_pikan_noheap(const vector<vector<int>>& mda) {
    vector<HqEntry> hq;

    for (int ppp = 0; ppp < 4 * N; ppp++) {
        // mda のコピーを作成
        vector<vector<int>> work_mda = mda;

        // single_pikan 呼び出し
        PikanResult res = single_pikan(ppp, work_mda);

        // hq に追加
        HqEntry entry;
        entry.neg_ref_count = -res.ref_count;
        entry.neg_del_count = -res.del_count;
        entry.ppp = ppp;
        entry.ref_record = res.route_record;

        hq.push_back(entry);
    }

    return hq;
}

// 比較演算子（Python の sorted(hq) 相当）
bool operator<(const HqEntry& a, const HqEntry& b) {
    if (a.neg_ref_count != b.neg_ref_count) return a.neg_ref_count < b.neg_ref_count;
    if (a.neg_del_count != b.neg_del_count) return a.neg_del_count < b.neg_del_count;
    return a.ppp < b.ppp;
}

// set の共通要素チェック
bool has_intersection(const set<pair<int,int>>& s1, const set<pair<int,int>>& s2) {
    for (const auto& x : s1) {
        if (s2.find(x) != s2.end()) return true;
    }
    return false;
}

// update_all_pikan2_noheap 関数
vector<HqEntry> update_all_pikan2_noheap(
    const vector<vector<int>>& mda,
    const set<pair<int,int>>& deleted_route,
    const vector<HqEntry>& hq,
    int N
) {
    vector<HqEntry> new_hq;

    // hq をソート（Python の sorted(hq) 相当）
    vector<HqEntry> sorted_hq = hq;
    sort(sorted_hq.begin(), sorted_hq.end());

    for (const auto& entry : sorted_hq) {
        if (has_intersection(deleted_route, entry.ref_record)) {
            // mda をコピーして再計算
            vector<vector<int>> work_mda = mda;
            PikanResult res = single_pikan(entry.ppp, work_mda);

            HqEntry new_entry;
            new_entry.neg_ref_count = -res.ref_count;
            new_entry.neg_del_count = -res.del_count;
            new_entry.ppp = entry.ppp;
            new_entry.ref_record = res.route_record;

            new_hq.push_back(new_entry);
        } else {
            // そのままコピー
            new_hq.push_back(entry);
        }
    }

    return new_hq;
}


int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    // 標準入力をすべて読み込む
    vector<string> lines;
    string line;
    while (getline(cin, line)) {
        if (!line.empty()) {
            // 両端の空白を削除
            line.erase(line.find_last_not_of(" \t\r\n") + 1);
            line.erase(0, line.find_first_not_of(" \t\r\n"));
            if (!line.empty()) lines.push_back(line);
        }
    }

    // Nを取得
    N = stoi(lines[0]);
    // f = SimpleFunc(N); // ← C++ では SimpleFunc の実装が必要

    // 光線の最大
    int Tmax = 1000;

    // 方向マッピング
    unordered_map<char, int> direction_map = {
        {'R', 1}, {'L', -1}, {'.', 0}
    };

    // 方向データ ma_org
    vector<vector<int8_t>> ma_org(N, vector<int8_t>(N));
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            ma_org[i][j] = direction_map[lines[1 + i][j]];
        }
    }

    // 数値データ da_org
    vector<vector<int8_t>> da_org(N, vector<int8_t>(N));
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            da_org[i][j] = lines[N + 1 + i][j] - '0';  // char→int
        }
    }

    // ミラー数 M
    int M = 0;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            if (da_org[i][j] != 0) M++;
        }
    }

    // mda_org = ma_org * da_org（要素ごとの積）
    vector<vector<int>> mda_org(N, vector<int>(N));
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            mda_org[i][j] = ma_org[i][j] * da_org[i][j];
        }
    }

    // デバッグ出力（必要なら）
    cerr << "N = " << N << ", M = " << M << "\n";

    // ma_org の中身を出力
    cerr << "ma_org:\n";
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            cerr << (int)ma_org[i][j] << " ";
        }
        cerr << "\n";
    }

    // da_org の中身を出力
    cerr << "da_org:\n";
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            cerr << (int)da_org[i][j] << " ";
        }
        cerr << "\n";
    }

    // mda_org の中身を出力
    cerr << "mda_org:\n";
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            cerr << mda_org[i][j] << " ";
        }
        cerr << "\n";
    }

        p2rc.resize(4*N);
        p2direc.resize(4*N);

    for (int p = 0; p < 4 * N; p++) {
        int side = p / N;
        int offset = p % N;

        if (side == 0) {          // 上辺 左→右
            p2rc[p] = {offset, 0};
            p2direc[p] = {0, 1};
        } else if (side == 1) {   // 右辺 上→下
            p2rc[p] = {N - 1, offset};
            p2direc[p] = {-1, 0};
        } else if (side == 2) {   // 下辺 右→左
            p2rc[p] = {N - offset - 1, N - 1};
            p2direc[p] = {0, -1};
        } else {                  // 左辺 下→上
            p2rc[p] = {0, N - offset - 1};
            p2direc[p] = {1, 0};
        }
    }

    // --- 動作確認用の出力 ---
    for (int p = 0; p < 4 * N; p++) {
        cout << "p=" << p
             << " rc=(" << p2rc[p].first << "," << p2rc[p].second << ")"
             << " dir=(" << p2direc[p].first << "," << p2direc[p].second << ")"
             << endl;
    }

        // --- ここで hq0 を作成 ---
        vector<HqEntry> hq0 = first_all_pikan_noheap(mda_org);

        // 動作確認用に出力
        cerr << "hq0 size = " << hq0.size() << "\n";
        for (const auto& entry : hq0) {
        cerr << "ppp=" << entry.ppp
                << " neg_ref_count=" << entry.neg_ref_count
                << " neg_del_count=" << entry.neg_del_count
                << " ref_record.size=" << entry.ref_record.size()
                << "\n";
        }

    return 0;
}
