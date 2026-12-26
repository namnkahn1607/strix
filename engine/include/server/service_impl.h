#pragma once

#include "cache.grpc.pb.h"
#include "cache.pb.h"

namespace strix::server {

class CacheServiceImpl final : public ipc::CacheService::Service {
public:
    CacheServiceImpl() = delete;

    grpc::Status Check(grpc::ServerContext* ctx, const ipc::CheckRequest* req,
                       ipc::CheckResponse* resp) override;

    grpc::Status Set(grpc::ServerContext* ctx, const ipc::SetRequest* req,
                     ipc::SetResponse* resp) override;
};

}  // namespace strix::server
