{{- define "specmesh.name" -}}{{ .Release.Name }}-specmesh{{- end -}}
{{- define "specmesh.labels" -}}
app.kubernetes.io/name: specmesh
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end -}}
