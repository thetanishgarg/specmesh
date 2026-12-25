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
  description = "CIDR allowed to reach the gateway (drafting devices). Default: allowed_cidr."
  type        = string
  default     = null
}

variable "auth" {
  description = "Require API keys. Create them with the command in the create_key output."
  type        = bool
  default     = true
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

variable "repo_ref" {
  description = "Branch or tag to deploy."
  type        = string
  default     = "main"
}

variable "idle_shutdown_minutes" {
  description = "Stop the instance after this many minutes without any request (0 = never)."
  type        = number
  default     = 60
}
