# One GPU VM running the SpecMesh stack (vLLM server + gateway + Prometheus + Grafana).
#   terraform init && terraform apply -var 'hf_token=...' -var 'allowed_cidr=1.2.3.4/32'
terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.0" }
  }
}

provider "aws" {
  region = var.region
}

locals {
  clients_cidr = coalesce(var.clients_cidr, var.allowed_cidr)
}

data "aws_ami" "dlami" {
  most_recent = true
  owners      = ["amazon"]
  filter {
    name   = "name"
    values = ["Deep Learning OSS Nvidia Driver AMI GPU PyTorch * (Ubuntu 22.04) *"]
  }
}

resource "aws_security_group" "specmesh" {
  name_prefix = "specmesh-"
  description = "SpecMesh gateway and server"

  ingress {
    description = "SMP/1 over WebSocket (gateway)"
    from_port   = 8640
    to_port     = 8640
    protocol    = "tcp"
    cidr_blocks = [local.clients_cidr]
  }
  ingress {
    description = "SMP/1 over QUIC (gateway)"
    from_port   = 4433
    to_port     = 4433
    protocol    = "udp"
    cidr_blocks = [local.clients_cidr]
  }
  ingress {
    description = "Server HTTP: OpenAI API, dashboard, metrics"
    from_port   = 8642
    to_port     = 8642
    protocol    = "tcp"
    cidr_blocks = [var.allowed_cidr]
  }
  ingress {
    description = "Grafana"
    from_port   = 3000
    to_port     = 3000
    protocol    = "tcp"
    cidr_blocks = [var.allowed_cidr]
  }
  ingress {
    description = "SSH"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [var.allowed_cidr]
  }
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "specmesh" {
  ami                                  = data.aws_ami.dlami.id
  instance_type                        = var.instance_type
  key_name                             = var.key_name
  vpc_security_group_ids               = [aws_security_group.specmesh.id]
  instance_initiated_shutdown_behavior = "stop"

  root_block_device {
    volume_size = var.disk_gb
    volume_type = "gp3"
    encrypted   = true
  }

  metadata_options {
    http_tokens = "required" # the user data holds the Hugging Face token
  }

  lifecycle {
    ignore_changes = [ami] # a newer image must not replace a running server
  }

  user_data = templatefile("${path.module}/user_data.sh.tftpl", {
    repo         = var.repo
    ref          = var.repo_ref
    model        = var.model
    auth         = var.auth
    hf_token     = var.hf_token
    idle_minutes = var.idle_shutdown_minutes
  })

  tags = { Name = "specmesh", Project = "specmesh" }
}
