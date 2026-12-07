output "public_ip" {
  value = aws_instance.specmesh.public_ip
}

output "gateway_ws" {
  value = "ws://${aws_instance.specmesh.public_ip}:8640"
}

output "openai_api" {
  value = "http://${aws_instance.specmesh.public_ip}:8642/v1"
}

output "dashboard" {
  value = "http://${aws_instance.specmesh.public_ip}:8642/dashboard"
}
