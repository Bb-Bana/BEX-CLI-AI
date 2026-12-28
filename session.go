package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

const maxSessionSize = 10 << 20

type chatSession struct {
	Messages []message `json:"messages"`
}

func validateSessionName(name string) error {
	if len(name) == 0 || len(name) > 64 {
		return errors.New("session name must be 1-64 letters, digits, hyphens, or underscores")
	}
	for _, r := range name {
		if !(r >= 'a' && r <= 'z') && !(r >= 'A' && r <= 'Z') &&
			!(r >= '0' && r <= '9') && r != '-' && r != '_' {
			return errors.New("session name must be 1-64 letters, digits, hyphens, or underscores")
		}
	}
	return nil
}

func sessionDirectory() (string, error) {
	dir, err := os.UserConfigDir()
	if err != nil {
		return "", fmt.Errorf("find user config directory: %w", err)
	}
	return filepath.Join(dir, "bex", "sessions"), nil
}

func loadSession(name string) ([]message, error) {
	if err := validateSessionName(name); err != nil {
		return nil, err
	}
	dir, err := sessionDirectory()
	if err != nil {
		return nil, err
	}
	path := filepath.Join(dir, name+".json")
	info, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("read session %q: %w", name, err)
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("session %q is not a regular file", name)
	}
	if info.Size() > maxSessionSize {
		return nil, fmt.Errorf("session %q exceeds the 10 MiB limit", name)
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open session %q: %w", name, err)
	}
	data, readErr := io.ReadAll(io.LimitReader(file, maxSessionSize+1))
	closeErr := file.Close()
	if readErr != nil {
		return nil, fmt.Errorf("read session %q: %w", name, readErr)
	}
	if closeErr != nil {
		return nil, fmt.Errorf("close session %q: %w", name, closeErr)
	}
	if len(data) > maxSessionSize {
		return nil, fmt.Errorf("session %q exceeds the 10 MiB limit", name)
	}
	var session chatSession
	if err := json.Unmarshal(data, &session); err != nil {
		return nil, fmt.Errorf("decode session %q: %w", name, err)
	}
	for _, item := range session.Messages {
		if item.Role != "user" && item.Role != "assistant" {
			return nil, fmt.Errorf("session %q contains unsupported role %q", name, item.Role)
		}
	}
	return session.Messages, nil
}

func saveSession(name string, messages []message) error {
	if err := validateSessionName(name); err != nil {
		return err
	}
	for _, item := range messages {
		if item.Role != "user" && item.Role != "assistant" {
			return fmt.Errorf("cannot save session message with role %q", item.Role)
		}
	}
	dir, err := sessionDirectory()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(dir, 0700); err != nil {
		return fmt.Errorf("create session directory: %w", err)
	}
	data, err := json.MarshalIndent(chatSession{Messages: messages}, "", "  ")
	if err != nil {
		return fmt.Errorf("encode session: %w", err)
	}
	if len(data) > maxSessionSize {
		return errors.New("session exceeds the 10 MiB limit")
	}
	temp, err := os.CreateTemp(dir, ".session-*.tmp")
	if err != nil {
		return fmt.Errorf("create temporary session: %w", err)
	}
	tempPath := temp.Name()
	defer os.Remove(tempPath)
	if err := temp.Chmod(0600); err != nil {
		temp.Close()
		return fmt.Errorf("set session permissions: %w", err)
	}
	if _, err := temp.Write(append(data, '\n')); err != nil {
		temp.Close()
		return fmt.Errorf("write session: %w", err)
	}
	if err := temp.Close(); err != nil {
		return fmt.Errorf("close session: %w", err)
	}
	if err := os.Rename(tempPath, filepath.Join(dir, name+".json")); err != nil {
		return fmt.Errorf("save session: %w", err)
	}
	return nil
}

func listSessions(w io.Writer) error {
	dir, err := sessionDirectory()
	if err != nil {
		return err
	}
	entries, err := os.ReadDir(dir)
	if errors.Is(err, os.ErrNotExist) {
		fmt.Fprintln(w, "No saved sessions.")
		return nil
	}
	if err != nil {
		return fmt.Errorf("list sessions: %w", err)
	}
	var names []string
	for _, entry := range entries {
		if entry.Type().IsRegular() && strings.HasSuffix(entry.Name(), ".json") {
			names = append(names, strings.TrimSuffix(entry.Name(), ".json"))
		}
	}
	sort.Strings(names)
	if len(names) == 0 {
		fmt.Fprintln(w, "No saved sessions.")
		return nil
	}
	for _, name := range names {
		fmt.Fprintln(w, name)
	}
	return nil
}
