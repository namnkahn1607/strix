package engine

import (
	"context"
	"errors"
	"strings"
	"strix/internal/pb"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/connectivity"
	"google.golang.org/grpc/credentials/insecure"
)

const (
	DefaultCheckTimeout = 50 * time.Millisecond
	DefaultSetTimeout   = 50 * time.Millisecond
)

type ClientConfig struct {
	SocketPath   string
	CheckTimeout time.Duration
	SetTimeout   time.Duration
}

type CheckResult struct {
	State         pb.CacheState
	NodeID        uint32
	CachedPayload []byte
}

type Client struct {
	conn         *grpc.ClientConn
	stub         pb.CacheServiceClient
	checkTimeout time.Duration
	setTimeout   time.Duration
}

func NewClient(cfg ClientConfig) (*Client, error) {
	socketPath := strings.TrimSpace(cfg.SocketPath)
	if socketPath == "" {
		return nil, errors.New("cache socket path must not be empty")
	}

	checkTimeout := cfg.CheckTimeout
	if checkTimeout <= 0 {
		checkTimeout = DefaultCheckTimeout
	}
	setTimeout := cfg.SetTimeout
	if setTimeout <= 0 {
		setTimeout = DefaultSetTimeout
	}

	// Use "unix:<path>" rather than "unix://<path>": gRPC-Go's unix resolver
	// rejects non-empty URL.Host for relative paths, while "unix:" works for
	// both absolute and relative socket paths.
	target := socketPath
	if !strings.HasPrefix(target, "unix:") && !strings.HasPrefix(target, "unix-abstract:") {
		target = "unix:" + target
	}

	conn, err := grpc.NewClient(target, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		return nil, err
	}
	// Initiate background connection eagerly without blocking startup.
	conn.Connect()

	return &Client{
		conn:         conn,
		stub:         pb.NewCacheServiceClient(conn),
		checkTimeout: checkTimeout,
		setTimeout:   setTimeout,
	}, nil
}

func (c *Client) Check(ctx context.Context, prompt string) (CheckResult, error) {
	rpcCtx, cancel := context.WithTimeout(ctx, c.checkTimeout)
	defer cancel()

	resp, err := c.stub.Check(rpcCtx, &pb.CheckRequest{Prompt: prompt})
	if err != nil {
		return CheckResult{}, err
	}
	return CheckResult{
		State:         resp.GetCheckState(),
		NodeID:        resp.GetNodeId(),
		CachedPayload: resp.GetCachedPayload(),
	}, nil
}

func (c *Client) Set(ctx context.Context, nodeID uint32, payload []byte) (bool, error) {
	rpcCtx, cancel := context.WithTimeout(ctx, c.checkTimeout)
	defer cancel()

	resp, err := c.stub.Set(rpcCtx, &pb.SetRequest{
		NodeId:          nodeID,
		UncachedPayload: payload,
	})
	if err != nil {
		return false, err
	}
	return resp.GetSuccess(), nil
}

// Ready reports whether the gRPC connection reaches connectivity.Ready before
// ctx expires, without issuing a dummy RPC.
func (c *Client) Ready(ctx context.Context) bool {
	for {
		state := c.conn.GetState()
		switch state {
		case connectivity.Ready:
			return true
		case connectivity.Idle:
			c.conn.Connect()
			if !c.conn.WaitForStateChange(ctx, state) {
				return false
			}
		case connectivity.Connecting:
			if !c.conn.WaitForStateChange(ctx, state) {
				return false
			}
		default: // TransientFailure, Shutdown
			return false
		}
	}
}

func (c *Client) Close() error {
	return c.conn.Close()
}
