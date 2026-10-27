// Testbench: loads the exported .mem files, then checks bert_tiny() against the Python reference.
//   check 1: 6 test sentences, EVERY stage compared with the exported expected values
//   check 2: all 872 SST-2 validation sentences, logits compared exactly
// usage: tb_bert_tiny <path to bert_tiny_int/hw_export>      exit code 0 = everything matched
//        tb_bert_tiny <path to hw_export> <0..5>             only that one test sentence, only its 2 logits (for cosim)
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "bert_layout.h"
#include "bert_tiny.h"

// read a .mem file (one hex value per line, two's complement of `bits`) into integers
static bool read_mem(const std::string &path, int bits, bool is_signed, std::vector<int64_t> &out) {
  std::ifstream f(path.c_str());
  if (!f) return false;
  out.clear();
  std::string tok;
  while (f >> tok) {
    int64_t v = (int64_t)std::strtoull(tok.c_str(), NULL, 16);
    if (is_signed && v >= ((int64_t)1 << (bits - 1))) v -= ((int64_t)1 << bits);
    out.push_back(v);
  }
  return true;
}

int main(int argc, char **argv) {
  const std::string root = argc > 1 ? argv[1] : "../bert_tiny_int/hw_export";
  if ((-5 >> 1) != -3 || (-7 / 2) != -3) {
    std::printf("FAIL: this compiler's >> or / on negative ints does not match the spec\n");
    return 1;
  }

  // ---- load weights into the two memories ----
  static_assert(BERT_W8_SIZE % 8 == 0, "bert_layout.h is out of date: rerun bert_tiny_int/gen_hls_files.py");
  std::vector<int8_t> w8(BERT_W8_SIZE);
  const uint64_t *w64 = (const uint64_t *)w8.data();   // the same memory seen as 64-bit words (the weight port)
  std::vector<int32_t> p32(BERT_P32_SIZE);
  std::vector<int64_t> tmp;
  for (int i = 0; i < LAYOUT_COUNT; i++) {
    const LayoutEntry &e = LAYOUT[i];
    if (!read_mem(root + "/" + e.file, e.bits, e.is_signed, tmp) || (long)tmp.size() != e.count) {
      std::printf("FAIL: cannot load %s (%zu values, expected %ld)\n", e.file, tmp.size(), e.count);
      return 1;
    }
    const std::string nm = e.name;
    if (e.target == 0 && nm.compare(nm.size() - 2, 2, "_w") == 0 && e.off % 8 != 0) {
      std::printf("FAIL: weight matrix %s starts at byte %ld, not a multiple of 8: rerun gen_hls_files.py\n", e.name, e.off);
      return 1;
    }
    for (long k = 0; k < e.count; k++) {
      if (e.target == 0) w8[e.off + k] = (int8_t)tmp[k];
      else p32[e.off + k] = (int32_t)tmp[k];
    }
  }
  std::printf("loaded %d arrays: w8 %ld bytes, p32 %ld words\n", LAYOUT_COUNT, (long)BERT_W8_SIZE, (long)BERT_P32_SIZE);

  // ---- single-sentence mode (second argument = 0..5): ONE call of bert_tiny, only the 2 logits are checked.
  // This is what C/RTL cosimulation needs: every call is re-run in the (slow) RTL simulator.
  if (argc > 2) {
    const int s = std::atoi(argv[2]);
    const std::string dir = root + "/vectors/s" + std::to_string(s);
    std::vector<int64_t> ids, expect;
    if (!read_mem(dir + "/ids.mem", 16, false, ids) || !read_mem(dir + "/logits.mem", 16, true, expect) ||
        expect.size() != 2) {
      std::printf("FAIL: cannot load test sentence %s\n", dir.c_str());
      return 1;
    }
    int16_t tok[N_MAX] = {0}, logits[2] = {0, 0};
    for (size_t j = 0; j < ids.size(); j++) tok[j] = (int16_t)ids[j];
    bert_tiny(tok, (int)ids.size(), w8.data(), w64, p32.data(), logits);
    const bool ok1 = logits[0] == expect[0] && logits[1] == expect[1];
    std::printf("single sentence s%d: n=%zu logits=[%d, %d] expected=[%d, %d]\n", s, ids.size(), logits[0], logits[1],
                (int)expect[0], (int)expect[1]);
    std::printf("%s\n", ok1 ? "PASS: logits match the Python reference" : "FAIL: logits differ from the Python reference");
    return ok1 ? 0 : 1;
  }

  // ---- check 1: stage-by-stage on the 6 test sentences ----
  std::vector<std::string> stages;
  stages.push_back("emb_sum");
  stages.push_back("emb_out");
  const char *per_layer[] = {"q", "k", "v", "scores", "probs", "ctx", "o", "res1", "ln1", "ffn1", "gelu", "ffn2", "res2", "ln2"};
  for (int l = 0; l < NLAYER; l++)
    for (size_t s = 0; s < sizeof(per_layer) / sizeof(per_layer[0]); s++)
      stages.push_back("l" + std::to_string(l) + "." + per_layer[s]);
  stages.push_back("pool_pre");
  stages.push_back("pool_out");
  stages.push_back("logits");

  int bad = 0;
  long compared = 0;
  for (int s = 0;; s++) {
    const std::string dir = root + "/vectors/s" + std::to_string(s);
    std::vector<int64_t> ids;
    if (!read_mem(dir + "/ids.mem", 16, false, ids)) break;
    int16_t tok[N_MAX] = {0}, logits[2];
    for (size_t j = 0; j < ids.size(); j++) tok[j] = (int16_t)ids[j];
    bert_tiny(tok, (int)ids.size(), w8.data(), w64, p32.data(), logits);
    int stage_bad = 0;
    for (size_t k = 0; k < stages.size(); k++) {
      std::ifstream probe((dir + "/" + stages[k] + ".mem").c_str());
      std::string first;
      probe >> first;
      const int bits = (int)first.size() * 4;
      const bool sgn = stages[k].find("probs") == std::string::npos;
      std::vector<int64_t> exp;
      read_mem(dir + "/" + stages[k] + ".mem", bits, sgn, exp);
      const std::vector<int32_t> &got = g_taps[stages[k]];
      bool same = got.size() == exp.size();
      for (size_t i = 0; same && i < exp.size(); i++) same = (got[i] == exp[i]);
      if (!same) {
        if (stage_bad++ == 0) std::printf("  s%d: first differing stage is %s\n", s, stages[k].c_str());
        bad++;
      }
      compared += (long)exp.size();
    }
    std::printf("s%d: n=%2zu logits=[%d, %d]  %s\n", s, ids.size(), logits[0], logits[1],
                stage_bad ? "MISMATCH" : "all stages match");
  }

  // ---- check 2: all validation sentences ----
  std::ifstream reg((root + "/regression/val_logits.txt").c_str());
  int total = 0, mism = 0, correct = 0;
  std::string line;
  while (std::getline(reg, line)) {
    std::istringstream ss(line);
    int idx, label, n;
    ss >> idx >> label >> n;
    int16_t tok[N_MAX] = {0}, logits[2];
    for (int j = 0; j < n; j++) {
      int v;
      ss >> v;
      tok[j] = (int16_t)v;
    }
    int e0, e1;
    ss >> e0 >> e1;
    bert_tiny(tok, n, w8.data(), w64, p32.data(), logits);
    total++;
    if (logits[0] != e0 || logits[1] != e1) {
      if (mism++ < 5) std::printf("  sentence %d: got [%d,%d] expected [%d,%d]\n", idx, logits[0], logits[1], e0, e1);
    }
    correct += ((logits[1] > logits[0] ? 1 : 0) == label);
  }
  std::printf("validation set: %d sentences, %d logit mismatches, accuracy %.2f%%\n", total, mism,
              total ? 100.0 * correct / total : 0.0);

  const bool ok = bad == 0 && total > 0 && mism == 0;
  std::printf("%s (%ld stage values compared)\n", ok ? "PASS: bit-exact match with the Python reference" : "FAIL", compared);
  return ok ? 0 : 1;
}
