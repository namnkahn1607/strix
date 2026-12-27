#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "embed/tokenizer.h"

namespace strix::embed {
namespace {

std::filesystem::path ModelDir() {
    return std::filesystem::path(STRIX_MODELS_DIR) / "mdbr-leaf-mt";
}

class TokenizerParityTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        TokenizerConfig cfg{
            .model_path       = ModelDir() / "tokenizer.onnx",
            .max_tokens       = 512,
            .intra_op_threads = 1,
        };
        auto res = Tokenizer::Create(cfg);
        ASSERT_TRUE(res.Ok()) << res.GetStatus().message;
        tokenizer_ = std::make_unique<Tokenizer>(std::move(res.Value()));
    }

    static void TearDownTestSuite() { tokenizer_.reset(); }

    static inline std::unique_ptr<Tokenizer> tokenizer_;
};

TEST_F(TokenizerParityTest, MatchesHuggingFaceGoldenFixture) {
    const auto    fixture_path = ModelDir() / "tokenizer_parity.json";
    std::ifstream in(fixture_path);
    ASSERT_TRUE(in.is_open()) << "Failed to open fixture: " << fixture_path;

    const nlohmann::json fixture = nlohmann::json::parse(in);
    ASSERT_EQ(fixture.at("max_tokens").get<std::size_t>(), tokenizer_->MaxTokens());

    const auto& cases = fixture.at("cases");
    ASSERT_FALSE(cases.empty());

    for (const auto& c : cases) {
        const std::string name            = c.at("name").get<std::string>();
        const std::string text            = c.at("text").get<std::string>();
        const bool        expect_overflow = c.at("expect_overflow").get<bool>();

        const auto exp_ids  = c.at("input_ids").get<std::vector<std::int64_t>>();
        const auto exp_mask = c.at("attention_mask").get<std::vector<std::int64_t>>();
        const auto exp_type = c.at("token_type_ids").get<std::vector<std::int64_t>>();

        SCOPED_TRACE(name);

        const auto raw = tokenizer_->EncodeUnchecked(text);
        ASSERT_TRUE(raw.Ok()) << raw.GetStatus().message;
        EXPECT_EQ(raw.Value().input_ids, exp_ids);
        EXPECT_EQ(raw.Value().attention_mask, exp_mask);
        EXPECT_EQ(raw.Value().token_type_ids, exp_type);

        const auto checked = tokenizer_->Encode(text);
        if (expect_overflow) {
            EXPECT_EQ(checked.GetStatus().code, ErrorCode::kTokenLimitExceeded);
        } else {
            ASSERT_TRUE(checked.Ok()) << checked.GetStatus().message;
            EXPECT_EQ(checked.Value().input_ids, exp_ids);
            EXPECT_EQ(checked.Value().attention_mask, exp_mask);
            EXPECT_EQ(checked.Value().token_type_ids, exp_type);
        }
    }
}

TEST(TokenizerConfigTest, RejectsInvalidConfig) {
    {
        TokenizerConfig cfg{
            .model_path       = ModelDir() / "tokenizer.onnx",
            .max_tokens       = 0,
            .intra_op_threads = 1,
        };
        const auto res = Tokenizer::Create(cfg);
        EXPECT_EQ(res.GetStatus().code, ErrorCode::kInvalidArgument);
    }
    {
        TokenizerConfig cfg{
            .model_path       = ModelDir() / "tokenizer.onnx",
            .max_tokens       = 512,
            .intra_op_threads = 0,
        };
        const auto res = Tokenizer::Create(cfg);
        EXPECT_EQ(res.GetStatus().code, ErrorCode::kInvalidArgument);
    }
    {
        TokenizerConfig cfg{
            .model_path       = ModelDir() / "does_not_exist.onnx",
            .max_tokens       = 512,
            .intra_op_threads = 1,
        };
        const auto res = Tokenizer::Create(cfg);
        EXPECT_EQ(res.GetStatus().code, ErrorCode::kLoadError);
    }
}

}  // namespace
}  // namespace strix::embed
