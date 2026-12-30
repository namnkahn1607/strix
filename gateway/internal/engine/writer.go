package engine

import (
	"context"
	"log/slog"
	"sync"
	"time"
)

const (
	DefaultWriterWorkers   = 4
	DefaultWriterQueueSize = 256
)

type Setter interface {
	Set(ctx context.Context, nodeID uint32, payload []byte) (bool, error)
}

type WriterConfig struct {
	Workers    int
	QueueSize  int
	SetTimeout time.Duration
	Logger     *slog.Logger
}

type setJob struct {
	nodeID  uint32
	payload []byte
}

// Writer dispatches asynchronous cache Set() RPCs through a bounded worker pool.
// Jobs are detached from HTTP request contexts and dropped immediately when the
// queue is full or closed.
type Writer struct {
	setter     Setter
	setTimeout time.Duration
	logger     *slog.Logger

	jobs    chan setJob
	baseCtx context.Context
	cancel  context.CancelFunc

	mu        sync.RWMutex
	closed    bool
	closeOnce sync.Once
	wg        sync.WaitGroup
}

func NewWriter(setter Setter, cfg WriterConfig) *Writer {
	if setter == nil {
		panic("engine: NewWriter called with nil setter")
	}
	workers := cfg.Workers
	if workers <= 0 {
		workers = DefaultWriterWorkers
	}
	queueSize := cfg.QueueSize
	if queueSize <= 0 {
		queueSize = DefaultWriterQueueSize
	}
	setTimeout := cfg.SetTimeout
	if setTimeout <= 0 {
		setTimeout = DefaultSetTimeout
	}
	logger := cfg.Logger
	if logger == nil {
		logger = slog.Default()
	}

	baseCtx, cancel := context.WithCancel(context.Background())
	w := &Writer{
		setter:     setter,
		setTimeout: setTimeout,
		logger:     logger,
		jobs:       make(chan setJob, queueSize),
		baseCtx:    baseCtx,
		cancel:     cancel,
	}

	w.wg.Add(workers)
	for range workers {
		go w.worker()
	}
	return w
}

func (w *Writer) worker() {
	defer w.wg.Done()
	for job := range w.jobs {
		w.runJob(job)
	}
}

func (w *Writer) runJob(job setJob) {
	ctx, cancel := context.WithTimeout(w.baseCtx, w.setTimeout)
	defer cancel()

	ok, err := w.setter.Set(ctx, job.nodeID, job.payload)
	if err != nil {
		w.logger.Warn("cache set rpc failed",
			slog.Uint64("node_id", uint64(job.nodeID)),
			slog.Int("payload_bytes", len(job.payload)),
			slog.Any("err", err),
		)
		return
	}
	if !ok {
		w.logger.Warn("cache set rejected by engine",
			slog.Uint64("node_id", uint64(job.nodeID)),
			slog.Int("payload_bytes", len(job.payload)),
		)
		return
	}
}

// Enqueue attempts a non-blocking handoff of a Set job to the worker pool.
// Ownership of payload transfers to Writer on call; callers must not mutate it
// afterwards. Returns false if the queue is full or the writer is closing/closed.
func (w *Writer) Enqueue(nodeID uint32, payload []byte) bool {
	w.mu.RLock()
	if w.closed {
		w.mu.RUnlock()
		return false
	}
	select {
	case w.jobs <- setJob{nodeID: nodeID, payload: payload}:
		w.mu.RUnlock()
		return true
	default:
		w.mu.RUnlock()
		w.logger.Warn("cache set queue full, dropping write-back",
			slog.Uint64("node_id", uint64(nodeID)),
			slog.Int("payload_bytes", len(payload)),
		)
		return false
	}
}

// Close stops accepting new jobs and waits for queued jobs to drain until ctx
// expires. If ctx expires first, in-flight RPCs are canceled and remaining
// queued jobs are counted as dropped before waiting for workers to exit.
func (w *Writer) Close(ctx context.Context) error {
	w.closeOnce.Do(func() {
		w.mu.Lock()
		w.closed = true
		close(w.jobs)
		w.mu.Unlock()
	})

	done := make(chan struct{})
	go func() {
		w.wg.Wait()
		close(done)
	}()

	select {
	case <-done:
		w.cancel()
		return nil
	case <-ctx.Done():
		w.cancel()
		<-done
		return ctx.Err()
	}
}
