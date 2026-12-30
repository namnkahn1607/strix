package engine

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"sync"
	"testing"
	"time"
)

type fakeSetter struct {
	fn func(ctx context.Context, nodeID uint32, payload []byte) (bool, error)
}

func (f fakeSetter) Set(ctx context.Context, nodeID uint32, payload []byte) (bool, error) {
	return f.fn(ctx, nodeID, payload)
}

func discardLogger() *slog.Logger {
	return slog.New(slog.NewTextHandler(io.Discard, nil))
}

func TestWriterOutcomes(t *testing.T) {
	setter := fakeSetter{
		fn: func(ctx context.Context, nodeID uint32, payload []byte) (bool, error) {
			switch nodeID {
			case 1:
				return true, nil
			case 2:
				return false, nil
			default:
				return false, errors.New("boom")
			}
		},
	}

	w := NewWriter(setter, WriterConfig{
		Workers:    2,
		QueueSize:  8,
		SetTimeout: 100 * time.Millisecond,
		Logger:     discardLogger(),
	})

	for _, id := range []uint32{1, 2, 3} {
		if !w.Enqueue(id, []byte("payload")) {
			t.Fatalf("Enqueue(%d) = false, want true", id)
		}
	}

	if err := w.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}

	want := WriterStats{Enqueued: 3, Dropped: 0, Succeeded: 1, Rejected: 1, Failed: 1}
	if got := w.Stats(); got != want {
		t.Fatalf("Stats = %+v, want %+v", got, want)
	}
}

func TestWriterDropOnFull(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	var once sync.Once

	setter := fakeSetter{
		fn: func(_ context.Context, _ uint32, _ []byte) (bool, error) {
			once.Do(func() { close(started) })
			<-release
			return true, nil
		},
	}

	w := NewWriter(setter, WriterConfig{
		Workers:    1,
		QueueSize:  2,
		SetTimeout: time.Second,
		Logger:     discardLogger(),
	})

	if !w.Enqueue(1, []byte("p1")) {
		t.Fatal("Enqueue(1) = false, want true")
	}
	<-started

	if !w.Enqueue(2, []byte("p2")) {
		t.Fatal("Enqueue(2) = false, want true")
	}
	if !w.Enqueue(3, []byte("p3")) {
		t.Fatal("Enqueue(3) = false, want true")
	}
	if w.Enqueue(4, []byte("p4")) {
		t.Fatal("Enqueue(4) = true, want false (queue full)")
	}

	close(release)
	if err := w.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}

	want := WriterStats{Enqueued: 3, Dropped: 1, Succeeded: 3}
	if got := w.Stats(); got != want {
		t.Fatalf("Stats = %+v, want %+v", got, want)
	}
}

func TestWriterPerJobTimeout(t *testing.T) {
	setter := fakeSetter{
		fn: func(ctx context.Context, _ uint32, _ []byte) (bool, error) {
			<-ctx.Done()
			return false, ctx.Err()
		},
	}

	w := NewWriter(setter, WriterConfig{
		Workers:    1,
		QueueSize:  4,
		SetTimeout: 25 * time.Millisecond,
		Logger:     discardLogger(),
	})

	if !w.Enqueue(1, []byte("slow")) {
		t.Fatal("Enqueue(1) = false, want true")
	}

	if err := w.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}

	want := WriterStats{Enqueued: 1, Failed: 1}
	if got := w.Stats(); got != want {
		t.Fatalf("Stats = %+v, want %+v", got, want)
	}
}

func TestWriterEnqueueAfterClose(t *testing.T) {
	setter := fakeSetter{
		fn: func(_ context.Context, _ uint32, _ []byte) (bool, error) {
			return true, nil
		},
	}
	w := NewWriter(setter, WriterConfig{Logger: discardLogger()})
	if err := w.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if w.Enqueue(1, []byte("after-close")) {
		t.Fatal("Enqueue after Close = true, want false")
	}
	want := WriterStats{Dropped: 1}
	if got := w.Stats(); got != want {
		t.Fatalf("Stats = %+v, want %+v", got, want)
	}
}

func TestWriterCloseDrainTimeout(t *testing.T) {
	started := make(chan struct{})
	var once sync.Once

	setter := fakeSetter{
		fn: func(ctx context.Context, _ uint32, _ []byte) (bool, error) {
			once.Do(func() { close(started) })
			<-ctx.Done()
			return false, ctx.Err()
		},
	}

	w := NewWriter(setter, WriterConfig{
		Workers:    1,
		QueueSize:  4,
		SetTimeout: time.Second,
		Logger:     discardLogger(),
	})

	if !w.Enqueue(1, []byte("in-flight")) {
		t.Fatal("Enqueue(1) = false, want true")
	}
	<-started
	if !w.Enqueue(2, []byte("queued-1")) {
		t.Fatal("Enqueue(2) = false, want true")
	}
	if !w.Enqueue(3, []byte("queued-2")) {
		t.Fatal("Enqueue(3) = false, want true")
	}

	closeCtx, cancel := context.WithTimeout(context.Background(), 25*time.Millisecond)
	defer cancel()
	err := w.Close(closeCtx)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Close err = %v, want %v", err, context.DeadlineExceeded)
	}

	want := WriterStats{Enqueued: 3, Failed: 1, Dropped: 2}
	if got := w.Stats(); got != want {
		t.Fatalf("Stats = %+v, want %+v", got, want)
	}
}

func TestWriterConcurrentEnqueueAndClose(t *testing.T) {
	setter := fakeSetter{
		fn: func(_ context.Context, _ uint32, _ []byte) (bool, error) {
			return true, nil
		},
	}

	w := NewWriter(setter, WriterConfig{
		Workers:    4,
		QueueSize:  32,
		SetTimeout: 100 * time.Millisecond,
		Logger:     discardLogger(),
	})

	const producers = 16
	const perProducer = 50
	var wg sync.WaitGroup
	wg.Add(producers)
	for p := range producers {
		go func(id int) {
			defer wg.Done()
			for i := range perProducer {
				w.Enqueue(uint32(id*100+i), []byte("data"))
			}
		}(p)
	}

	if err := w.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}
	wg.Wait()

	stats := w.Stats()
	if stats.Enqueued+stats.Dropped != producers*perProducer {
		t.Fatalf("expected enqueued+dropped=%d, got stats=%+v", producers*perProducer, stats)
	}
	if stats.Succeeded != stats.Enqueued {
		t.Fatalf("expected succeeded==enqueued, got stats=%+v", stats)
	}
}
