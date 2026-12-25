package core

import "testing"

// Structured image fields on SearchResult must win over the legacy
// Description-string parsing in EnrichImageResult; the description remains
// the fallback for engines that do not populate the new fields.
func TestEnrichImageResultPrefersStructuredFields(t *testing.T) {
	raw := SearchResult{
		Rank:          2,
		URL:           "https://example.com/full.jpg",
		Title:         "Example",
		Description:   "Source Page: https://example.com/old, thumb_url:https://example.com/old-thumb.jpg, 10x20",
		ImageURL:      "https://example.com/full.jpg",
		ThumbnailURL:  "https://example.com/thumb.jpg",
		Width:         640,
		Height:        480,
		SourcePageURL: "https://example.com/page",
	}

	got := EnrichImageResult(raw, EnrichContext{Engine: "google"})

	if got.Image.URL != "https://example.com/full.jpg" {
		t.Errorf("Image.URL = %q, want structured image_url", got.Image.URL)
	}
	if got.Image.Thumbnail != "https://example.com/thumb.jpg" {
		t.Errorf("Image.Thumbnail = %q, want structured thumbnail_url", got.Image.Thumbnail)
	}
	if got.Image.Width != 640 || got.Image.Height != 480 {
		t.Errorf("dims = %dx%d, want structured 640x480", got.Image.Width, got.Image.Height)
	}
	if got.Source.PageURL != "https://example.com/page" {
		t.Errorf("Source.PageURL = %q, want structured source_page_url", got.Source.PageURL)
	}
	if got.Rank != 2 || got.Engine != "google" {
		t.Errorf("rank/engine = %d/%q, want 2/google", got.Rank, got.Engine)
	}
}

func TestEnrichImageResultFallsBackToDescription(t *testing.T) {
	raw := SearchResult{
		Rank:        1,
		URL:         "https://example.com/a.jpg",
		Title:       "Fallback",
		Description: "Source Page: https://example.com/page, thumb_url:https://example.com/thumb.jpg, 800x600",
	}

	got := EnrichImageResult(raw, EnrichContext{Engine: "yandex"})

	if got.Image.Thumbnail != "https://example.com/thumb.jpg" {
		t.Errorf("Image.Thumbnail = %q, want description thumb_url", got.Image.Thumbnail)
	}
	if got.Image.Width != 800 || got.Image.Height != 600 {
		t.Errorf("dims = %dx%d, want description 800x600", got.Image.Width, got.Image.Height)
	}
	if got.Source.PageURL != "https://example.com/page" {
		t.Errorf("Source.PageURL = %q, want description source page", got.Source.PageURL)
	}
}
