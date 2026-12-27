#include "embed/embedder.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace strix::embed {
namespace {

std::filesystem::path ModelDir() {
    return std::filesystem::path(STRIX_MODELS_DIR) / "mdbr-leaf-mt";
}

double Dot(const std::vector<float>& a, const std::vector<float>& b) {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return sum;
}

double Norm(const std::vector<float>& a) { return std::sqrt(Dot(a, a)); }

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float diff = std::fabs(a[i] - b[i]);
        if (diff > max_diff) max_diff = diff;
    }
    return max_diff;
}

bool AllFinite(const std::vector<float>& a) {
    for (const float v : a) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}

class EmbedderTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        EmbedderConfig cfg{
            .tokenizer_path = ModelDir() / "tokenizer.onnx",
            .model_path     = ModelDir() / "model.onnx",
        };
        auto res = Embedder::Create(cfg);
        ASSERT_TRUE(res.Ok()) << res.GetStatus().message;
        embedder_ = std::make_unique<Embedder>(std::move(res.Value()));
    }

    static void TearDownTestSuite() { embedder_.reset(); }

    static inline std::unique_ptr<Embedder> embedder_;
};

TEST_F(EmbedderTest, MetadataAndUnitNorm) {
    EXPECT_EQ(embedder_->Dim(), 1024U);
    EXPECT_EQ(embedder_->MaxTokens(), 512U);

    std::vector<float> out(embedder_->Dim());
    const Status       st = embedder_->Embed("how to reset my password", out);
    ASSERT_TRUE(st.Ok()) << st.message;
    EXPECT_TRUE(AllFinite(out));
    EXPECT_NEAR(Norm(out), 1.0, 1e-5);
}

TEST_F(EmbedderTest, DeterministicOutput) {
    std::vector<float> a(embedder_->Dim());
    std::vector<float> b(embedder_->Dim());

    ASSERT_TRUE(embedder_->Embed("semantic cache latency benchmark", a).Ok());
    ASSERT_TRUE(embedder_->Embed("semantic cache latency benchmark", b).Ok());
    EXPECT_EQ(MaxAbsDiff(a, b), 0.0f);
}

TEST_F(EmbedderTest, EmbedMatchesEmbedTokens) {
    const std::string text = "how to reset my password";

    std::vector<float> from_text(embedder_->Dim());
    ASSERT_TRUE(embedder_->Embed(text, from_text).Ok());

    const auto tok = embedder_->GetTokenizer().Encode(text);
    ASSERT_TRUE(tok.Ok()) << tok.GetStatus().message;

    std::vector<float> from_tokens(embedder_->Dim());
    const auto&        in = tok.Value();
    const Status       st =
        embedder_->EmbedTokens(in.input_ids, in.attention_mask, in.token_type_ids, from_tokens);
    ASSERT_TRUE(st.Ok()) << st.message;
    EXPECT_EQ(MaxAbsDiff(from_text, from_tokens), 0.0f);
}

TEST_F(EmbedderTest, SemanticSimilarityOrdering) {
    std::vector<float> q(embedder_->Dim());
    std::vector<float> similar(embedder_->Dim());
    std::vector<float> unrelated(embedder_->Dim());

    ASSERT_TRUE(embedder_->Embed("how to reset my password", q).Ok());
    ASSERT_TRUE(embedder_->Embed("forgot my password reset steps", similar).Ok());
    ASSERT_TRUE(embedder_->Embed("quantum entanglement in superconductors", unrelated).Ok());

    EXPECT_GT(Dot(q, similar), Dot(q, unrelated));
}

TEST_F(EmbedderTest, RejectsOverflowAndInvalidInputs) {
    std::vector<float> out(embedder_->Dim());

    std::string long_text;
    for (int i = 0; i < 520; ++i) { long_text += "hello "; }
    EXPECT_EQ(embedder_->Embed(long_text, out).code, ErrorCode::kTokenLimitExceeded);

    std::vector<float> wrong_dim(embedder_->Dim() - 1);
    EXPECT_EQ(embedder_->Embed("hello", wrong_dim).code, ErrorCode::kInvalidDim);
    EXPECT_EQ(embedder_->EmbedTokens({}, {}, {}, out).code, ErrorCode::kInvalidArgument);

    const std::vector<std::int64_t> ids{101, 102};
    const std::vector<std::int64_t> short_mask{1};
    const std::vector<std::int64_t> types{0, 0};
    EXPECT_EQ(embedder_->EmbedTokens(ids, short_mask, types, out).code,
              ErrorCode::kInvalidArgument);

    const std::vector<std::int64_t> long_ids(embedder_->MaxTokens() + 1, 7592);
    const std::vector<std::int64_t> long_mask(embedder_->MaxTokens() + 1, 1);
    const std::vector<std::int64_t> long_types(embedder_->MaxTokens() + 1, 0);
    EXPECT_EQ(embedder_->EmbedTokens(long_ids, long_mask, long_types, out).code,
              ErrorCode::kTokenLimitExceeded);
}

TEST_F(EmbedderTest, ConcurrentEmbedIsThreadSafe) {
    const std::string  query = "how to reset my password";
    std::vector<float> baseline(embedder_->Dim());
    ASSERT_TRUE(embedder_->Embed(query, baseline).Ok());

    constexpr std::size_t           kThreads = 4;
    std::vector<std::vector<float>> outputs(kThreads, std::vector<float>(embedder_->Dim()));
    std::vector<Status>             statuses(kThreads);
    std::vector<std::thread>        threads;
    threads.reserve(kThreads);

    for (std::size_t t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            for (int iter = 0; iter < 3; ++iter) {
                statuses[t] = embedder_->Embed(query, outputs[t]);
            }
        });
    }
    for (auto& th : threads) { th.join(); }

    for (std::size_t t = 0; t < kThreads; ++t) {
        ASSERT_TRUE(statuses[t].Ok()) << statuses[t].message;
        EXPECT_EQ(MaxAbsDiff(baseline, outputs[t]), 0.0f);
    }
}

TEST(EmbedderConfigTest, RejectsInvalidConfig) {
    {
        EmbedderConfig cfg{
            .tokenizer_path   = ModelDir() / "tokenizer.onnx",
            .model_path       = ModelDir() / "model.onnx",
            .intra_op_threads = 0,
        };
        EXPECT_EQ(Embedder::Create(cfg).GetStatus().code, ErrorCode::kInvalidArgument);
    }
    {
        EmbedderConfig cfg{
            .tokenizer_path   = ModelDir() / "tokenizer.onnx",
            .model_path       = ModelDir() / "model.onnx",
            .enable_profiling = true,
            .profile_prefix   = "",
        };
        EXPECT_EQ(Embedder::Create(cfg).GetStatus().code, ErrorCode::kInvalidArgument);
    }
    {
        EmbedderConfig cfg{
            .tokenizer_path = ModelDir() / "tokenizer.onnx",
            .model_path     = ModelDir() / "missing.onnx",
        };
        EXPECT_EQ(Embedder::Create(cfg).GetStatus().code, ErrorCode::kLoadError);
    }
}

}  // namespace
}  // namespace strix::embed
