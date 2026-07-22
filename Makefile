.PHONY: setup env backend frontend dev download-models i2v t2v clean help

ROOT_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ENV_FILE := $(ROOT_DIR)/.env

ifneq (,$(wildcard $(ENV_FILE)))
  include $(ENV_FILE)
  export
endif

MODELS_DIR ?= ./models
OUTPUTS_DIR ?= ./outputs
CONFIGS_DIR ?= ./configs
API_HOST ?= 127.0.0.1
API_PORT ?= 8000
FRONTEND_PORT ?= 5173
VITE_API_BASE_URL ?= http://$(API_HOST):$(API_PORT)
PYPI_MIRROR ?= https://pypi.tuna.tsinghua.edu.cn/simple
NPM_REGISTRY ?= https://registry.npmmirror.com
DEFAULT_PRESET ?= draft
DEFAULT_QUANT ?= Q4_K_M
DOWNLOAD_TASK ?= all

PYTHON ?= /opt/homebrew/bin/python3.12
ifeq ($(wildcard $(PYTHON)),)
  PYTHON := $(shell command -v python3.12 || command -v python3)
endif
PIP ?= $(PYTHON) -m pip
BACKEND_DIR := $(ROOT_DIR)/backend
FRONTEND_DIR := $(ROOT_DIR)/frontend
VENV := $(ROOT_DIR)/.venv
VENV_BIN := $(VENV)/bin

help:
	@echo "Targets:"
	@echo "  make setup            Copy .env and install backend + frontend deps"
	@echo "  make download-models  Download Wan2.2 I2V/T2V via ModelScope (manual)"
	@echo "  make backend          Start FastAPI backend"
	@echo "  make frontend         Start Vite frontend"
	@echo "  make dev              Start backend + frontend"
	@echo "  make i2v ARGS='...'   Run CLI image-to-video"
	@echo "  make t2v ARGS='...'   Run CLI text-to-video"
	@echo "  make clean            Remove venv, node_modules, caches"

env:
	@if [ ! -f "$(ENV_FILE)" ]; then \
		cp "$(ROOT_DIR)/.env.example" "$(ENV_FILE)"; \
		echo "Created .env from .env.example"; \
	else \
		echo ".env already exists"; \
	fi

setup: env
	@mkdir -p "$(MODELS_DIR)" "$(OUTPUTS_DIR)"
	@$(PYTHON) -m venv "$(VENV)"
	@$(VENV_BIN)/pip install -U pip -i "$(PYPI_MIRROR)"
	@$(VENV_BIN)/pip install -e "$(BACKEND_DIR)[dev]" -i "$(PYPI_MIRROR)"
	@cd "$(FRONTEND_DIR)" && npm install --registry="$(NPM_REGISTRY)"
	@echo "Setup complete. Models are NOT downloaded; run: make download-models"

download-models: env
	@$(VENV_BIN)/python "$(ROOT_DIR)/scripts/download_models.py" \
		--config "$(abspath $(CONFIGS_DIR))/models.yaml" \
		--models-dir "$(abspath $(MODELS_DIR))" \
		--quant "$(DEFAULT_QUANT)" \
		--mirror "$(VIDEO_MAKER_MIRROR)" \
		--task "$(DOWNLOAD_TASK)" \
		$(ARGS)

backend: env
	@MODELS_DIR="$(abspath $(MODELS_DIR))" \
	OUTPUTS_DIR="$(abspath $(OUTPUTS_DIR))" \
	CONFIGS_DIR="$(abspath $(CONFIGS_DIR))" \
	$(VENV_BIN)/uvicorn video_maker.api.app:app \
		--app-dir "$(BACKEND_DIR)/src" \
		--host "$(API_HOST)" \
		--port "$(API_PORT)" \
		--reload

frontend: env
	@cd "$(FRONTEND_DIR)" && \
		VITE_API_BASE_URL="$(VITE_API_BASE_URL)" \
		npm run dev -- --host --port "$(FRONTEND_PORT)"

dev:
	@$(MAKE) -j2 backend frontend

i2v: env
	@$(VENV_BIN)/video-maker i2v \
		--models-dir "$(abspath $(MODELS_DIR))" \
		--outputs-dir "$(abspath $(OUTPUTS_DIR))" \
		--configs-dir "$(abspath $(CONFIGS_DIR))" \
		--preset "$(DEFAULT_PRESET)" \
		$(ARGS)

t2v: env
	@$(VENV_BIN)/video-maker t2v \
		--models-dir "$(abspath $(MODELS_DIR))" \
		--outputs-dir "$(abspath $(OUTPUTS_DIR))" \
		--configs-dir "$(abspath $(CONFIGS_DIR))" \
		--preset "$(DEFAULT_PRESET)" \
		$(ARGS)

clean:
	@rm -rf "$(VENV)" "$(FRONTEND_DIR)/node_modules" "$(FRONTEND_DIR)/dist"
	@find "$(ROOT_DIR)" -type d -name '__pycache__' -prune -exec rm -rf {} +
	@echo "Cleaned venv, node_modules, and caches"
