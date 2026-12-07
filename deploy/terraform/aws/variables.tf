variable "region" {
  type    = string
  default = "us-east-1"
}

variable "instance_type" {
  description = "GPU instance: g5.xlarge (A10G 24 GB) fits 8B models; p4d/p5 for 70B."
  type        = string
  default     = "g5.xlarge"
}

variable "model" {
  type    = string
  default = "Qwen/Qwen3-8B"
}

variable "hf_token" {
  description = "Hugging Face token for gated models (optional)."
  type        = string
  default     = ""
  sensitive   = true
}

variable "allowed_cidr" {
  description = "CIDR allowed to reach SSH, Grafana and the server's HTTP port."
  type        = string
}

variable "clients_cidr" {
  description = "CIDR allowed to reach the gateway (drafting devices)."
  type        = string
  default     = "0.0.0.0/0"
}

variable "key_name" {
  description = "EC2 key pair for SSH (optional)."
  type        = string
  default     = null
}

variable "disk_gb" {
  type    = number
  default = 200
}

variable "repo" {
  type    = string
  default = "https://github.com/thetanishgarg/specmesh.git"
}

variable "idle_shutdown_minutes" {
  description = "Stop the instance after this many minutes without active sessions (0 = never)."
  type        = number
  default     = 60
}
