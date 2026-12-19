#include "server/service_impl.h"

namespace strix::rpc {

grpc::Status CacheServiceImpl::Check([[maybe_unused]] grpc::ServerContext*     ctx,
                                     [[maybe_unused]] const ipc::CheckRequest* req,
                                     [[maybe_unused]] ipc::CheckResponse*      resp) {
    return grpc::Status::OK;
}

grpc::Status CacheServiceImpl::Set([[maybe_unused]] grpc::ServerContext*   ctx,
                                   [[maybe_unused]] const ipc::SetRequest* req,
                                   [[maybe_unused]] ipc::SetResponse*      resp) {
    return grpc::Status::OK;
}

}  // namespace strix::rpc
