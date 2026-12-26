#include "server/service_impl.h"

namespace strix::server {

grpc::Status CacheServiceImpl::Check([[maybe_unused]] grpc::ServerContext*     ctx,
                                     [[maybe_unused]] const ipc::CheckRequest* res,
                                     [[maybe_unused]] ipc::CheckResponse*      resp) {
    return grpc::Status::OK;
}

grpc::Status CacheServiceImpl::Set([[maybe_unused]] grpc::ServerContext*   ctx,
                                   [[maybe_unused]] const ipc::SetRequest* res,
                                   [[maybe_unused]] ipc::SetResponse*      resp) {
    return grpc::Status::OK;
}

}  // namespace strix::server
