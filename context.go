package main

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"
)

const maxProjectInstructionsSize = 64 << 10

func systemPromptWithProjectContext(root, prompt string) (string, error) {
	var sections []string
	total := 0
	for _, name := range []string{"AGENTS.md", "BEX.md"} {
		candidate := filepath.Join(root, name)
		if _, err := os.Lstat(candidate); errors.Is(err, os.ErrNotExist) {
			continue
		} else if err != nil {
			return "", fmt.Errorf("inspect project context %s: %w", name, err)
		}
		path, err := workspacePath(root, name)
		if err != nil {
			return "", fmt.Errorf("resolve project context %s: %w", name, err)
		}
		info, err := os.Stat(path)
		if err != nil {
			return "", fmt.Errorf("stat project context %s: %w", name, err)
		}
		if !info.Mode().IsRegular() {
			return "", fmt.Errorf("project context %s is not a regular file", name)
		}
		if info.Size() > maxProjectInstructionsSize {
			return "", fmt.Errorf("project context %s exceeds the 64 KiB limit", name)
		}
		file, err := os.Open(path)
		if err != nil {
			return "", fmt.Errorf("open project context %s: %w", name, err)
		}
		content, readErr := io.ReadAll(io.LimitReader(file, maxProjectInstructionsSize+1))
		closeErr := file.Close()
		if readErr != nil {
			return "", fmt.Errorf("read project context %s: %w", name, readErr)
		}
		if closeErr != nil {
			return "", fmt.Errorf("close project context %s: %w", name, closeErr)
		}
		if len(content) > maxProjectInstructionsSize || !utf8.Valid(content) ||
			strings.IndexByte(string(content), 0) >= 0 {
			return "", fmt.Errorf("project context %s is too large or is not UTF-8 text", name)
		}
		total += len(content)
		if total > maxProjectInstructionsSize {
			return "", errors.New("combined project context exceeds the 64 KiB limit")
		}
		sections = append(sections, fmt.Sprintf("### %s\n%s", name, strings.TrimSpace(string(content))))
	}
	if len(sections) == 0 {
		return prompt, nil
	}
	return prompt + "\n\nProject instructions:\n" + strings.Join(sections, "\n\n"), nil
}
