package engine

import (
	"bytes"
	"context"
	"net"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"strix/internal/pb"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

type mockCacheServer struct {
	pb.UnimplementedCacheServiceServer
	checkFn func(ctx context.Context, req *pb.CheckRequest) (*pb.CheckResponse, error)
	setFn   func(ctx context.Context, req *pb.SetRequest) (*pb.SetResponse, error)
}

func (m *mockCacheServer) Check(ctx context.Context, req *pb.CheckRequest) (*pb.CheckResponse, error) {
	return m.checkFn(ctx, req)
}

func (m *mockCacheServer) Set(ctx context.Context, req *pb.SetRequest) (*pb.SetResponse, error) {
	return m.setFn(ctx, req)
}

func startMockServer(t *testing.T, srvImpl pb.CacheServiceServer) string {
	t.Helper()
	sockPath := filepath.Join(t.TempDir(), "strix.sock")
	lis, err := net.Listen("unix", sockPath)
	if err != nil {
		t.Fatalf("listen unix %s: %v", sockPath, err)
	}
	gs := grpc.NewServer()
	pb.RegisterCacheServiceServer(gs, srvImpl)

	go func() { _ = gs.Serve(lis) }()
	t.Cleanup(func() {
		gs.Stop()
		_ = lis.Close()
	})
	return sockPath
}

func TestNewClientEmptySocket(t *testing.T) {
	if _, err := NewClient(ClientConfig{SocketPath: "   "}); err == nil {
		t.Fatal("expected error for empty socket path, got nil")
	}
}

func TestClientUnavailable(t *testing.T) {
	sockPath := filepath.Join(t.TempDir(), "missing.sock")
	client, err := NewClient(ClientConfig{
		SocketPath:   sockPath,
		CheckTimeout: 50 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	t.Cleanup(func() { _ = client.Close() })

	readyCtx, readyCancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer readyCancel()
	if client.Ready(readyCtx) {
		t.Fatal("expected client.Ready to return false for missing socket")
	}

	if _, err := client.Check(context.Background(), "hello"); err == nil {
		t.Fatal("expected client.Check error for missing socket, got nil")
	}
}

func TestClientCheckStateAndSet(t *testing.T) {
	var (
		mu         sync.Mutex
		gotNodeID  uint32
		gotPayload []byte
	)
	mock := &mockCacheServer{
		checkFn: func(_ context.Context, req *pb.CheckRequest) (*pb.CheckResponse, error) {
			switch req.GetPrompt() {
			case "hit":
				return &pb.CheckResponse{
					CheckState:    pb.CacheState_CACHE_STATE_HIT,
					NodeId:        7,
					CachedPayload: []byte("cached-body"),
				}, nil
			case "miss":
				return &pb.CheckResponse{
					CheckState: pb.CacheState_CACHE_STATE_MISS,
					NodeId:     42,
				}, nil
			case "saturated":
				return &pb.CheckResponse{
					CheckState: pb.CacheState_CACHE_STATE_SATURATED,
				}, nil
			default:
				return &pb.CheckResponse{
					CheckState: pb.CacheState_CACHE_STATE_UNSPECIFIED,
				}, nil
			}
		},
		setFn: func(_ context.Context, req *pb.SetRequest) (*pb.SetResponse, error) {
			mu.Lock()
			gotNodeID = req.GetNodeId()
			gotPayload = append([]byte(nil), req.GetUncachedPayload()...)
			mu.Unlock()
			return &pb.SetResponse{Success: req.GetNodeId() == 42}, nil
		},
	}

	sockPath := startMockServer(t, mock)
	client, err := NewClient(ClientConfig{
		SocketPath:   sockPath,
		CheckTimeout: 200 * time.Millisecond,
		SetTimeout:   200 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	t.Cleanup(func() { _ = client.Close() })

	readyCtx, readyCancel := context.WithTimeout(context.Background(), time.Second)
	defer readyCancel()
	if !client.Ready(readyCtx) {
		t.Fatal("expect client.Ready to return true against live UDS server")
	}

	tests := []struct {
		prompt    string
		wantState pb.CacheState
		wantNode  uint32
		wantBody  []byte
	}{
		{"hit", pb.CacheState_CACHE_STATE_HIT, 7, []byte("cached-body")},
		{"miss", pb.CacheState_CACHE_STATE_MISS, 42, nil},
		{"saturated", pb.CacheState_CACHE_STATE_SATURATED, 0, nil},
		{"other", pb.CacheState_CACHE_STATE_UNSPECIFIED, 0, nil},
	}
	for _, tc := range tests {
		resp, err := client.Check(context.Background(), tc.prompt)
		if err != nil {
			t.Fatalf("Check(%q): %v", tc.prompt, err)
		}
		if resp.State != tc.wantState || resp.NodeID != tc.wantNode || !bytes.Equal(resp.CachedPayload, tc.wantBody) {
			t.Fatalf("Check(%q) = %+v, want state=%v node=%d body=%q", tc.prompt, resp, tc.wantState, tc.wantNode, tc.wantBody)
		}
	}

	ok, err := client.Set(context.Background(), 42, []byte("fresh-body"))
	if err != nil {
		t.Fatalf("Set(42): %v", err)
	}
	if !ok {
		t.Fatalf("Set(42) = false, want true")
	}
	mu.Lock()
	if gotNodeID != 42 || !bytes.Equal(gotPayload, []byte("fresh-body")) {
		t.Fatalf("server received node=%d payload=%q, want node=42 payload=%q", gotNodeID, gotPayload, "fresh-body")
	}
	mu.Unlock()

	ok, err = client.Set(context.Background(), 99, []byte("rejected"))
	if err != nil {
		t.Fatalf("Set(99): %v", err)
	}
	if ok {
		t.Fatal("Set(99) == true, want false")
	}
}

func TestClientCheckTimeout(t *testing.T) {
	mock := &mockCacheServer{
		checkFn: func(ctx context.Context, _ *pb.CheckRequest) (*pb.CheckResponse, error) {
			<-ctx.Done()
			return nil, status.FromContextError(ctx.Err()).Err()
		},
		setFn: func(_ context.Context, _ *pb.SetRequest) (*pb.SetResponse, error) {
			return &pb.SetResponse{Success: true}, nil
		},
	}

	sockPath := startMockServer(t, mock)
	client, err := NewClient(ClientConfig{
		SocketPath:   sockPath,
		CheckTimeout: 25 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	t.Cleanup(func() { _ = client.Close() })

	_, err = client.Check(context.Background(), "slow")
	if status.Code(err) != codes.DeadlineExceeded {
		t.Fatalf("Check error code = %v (err=%v), want %v", status.Code(err), err, codes.DeadlineExceeded)
	}
}
